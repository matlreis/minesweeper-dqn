import os
import math
import random
import time

import matplotlib.pyplot as plt
from gymnasium.wrappers import RecordVideo
import torch
import torch.nn as nn
import torch.optim as optim
from itertools import count

from dqn import DQN, ReplayMemory, Transition
from minesweeper_env import MinesweeperEnv
from params import *


# Ambiente
env = MinesweeperEnv()
eval_env = MinesweeperEnv()

# Dispositivo de execução
device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)

# Inicialização dos geradores aleatórios
random.seed(SEED)
torch.manual_seed(SEED)

# Inicialização das redes
policy_net = DQN().to(device)
target_net = DQN().to(device)
target_net.load_state_dict(policy_net.state_dict())

optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)
memory = ReplayMemory(MEMORY_CAPACITY)

steps_done = 0


def valid_actions(state):
    """Retorna uma máscara de ações válidas (células não reveladas)"""
    return state[:, UNREVEALED].flatten(1)


def random_action(state):
    """Retorna o índice de uma ação válida aleatória"""
    valid = valid_actions(state)[0].nonzero().flatten()
    return valid[random.randrange(len(valid))].view(1, 1)


def greedy_action(state):
    """Escolhe a ação gulosa"""
    with torch.no_grad():
        q_values = policy_net(state).masked_fill(~valid_actions(state), MASK_VALUE)
        return q_values.max(1).indices.view(1, 1)


def epsilon_greedy_action(state):
    """Escolhe uma ação com epsilon-greedy"""
    global steps_done
    sample = random.random()
    eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(-1.0 * steps_done / EPS_DECAY)
    steps_done += 1
    if sample > eps_threshold:
        return greedy_action(state)
    return random_action(state)


def optimize_model():
    """Realiza um passo de treino sobre um lote do replay buffer"""
    if len(memory) < BATCH_SIZE:
        return
    transitions = memory.sample(BATCH_SIZE)
    batch = Transition(*zip(*transitions))

    # Estados não terminais
    non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, batch.next_state)), device=device, dtype=torch.bool)
    non_final_next_states = torch.cat([s for s in batch.next_state if s is not None])
    state_batch = torch.cat(batch.state)
    action_batch = torch.cat(batch.action)
    reward_batch = torch.cat(batch.reward)

    # Q(s_t, a)
    state_action_values = policy_net(state_batch).gather(1, action_batch)

    # V(s_t+1)
    next_state_values = torch.zeros(BATCH_SIZE, device=device)
    with torch.no_grad():
        next_q = target_net(non_final_next_states)  # Q-valores para todo próximo estado (incluindo inválidos)
        next_q = next_q.masked_fill(~valid_actions(non_final_next_states), MASK_VALUE)  # Máscara de ações válidas
        next_state_values[non_final_mask] = next_q.max(1).values

    # Valor esperado
    expected_state_action_values = (next_state_values * GAMMA) + reward_batch

    # Perda de Huber
    criterion = nn.SmoothL1Loss()
    loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

    # Otimização do modelo
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_value_(policy_net.parameters(), 100)
    optimizer.step()

    return loss.detach()


def evaluate():
    """Joga EVAL_GAMES jogos com a política gulosa e retorna a taxa de vitória"""
    wins = 0
    for i in range(EVAL_GAMES):
        observation, info = eval_env.reset(seed=EVAL_SEED + i)
        state = torch.tensor(observation, device=device).unsqueeze(0)
        done = False
        while not done:
            action = greedy_action(state)
            observation, reward, terminated, truncated, info = eval_env.step(action.item())
            state = torch.tensor(observation, device=device).unsqueeze(0)
            done = terminated or truncated
        wins += info["win"]
    return wins / EVAL_GAMES


def plot_wins(episode_wins, eval_win_rates):
    """Salva um gráfico da taxa de vitória (média móvel dos últimos WINDOW episódios) de treino e de avaliação
    ao longo do treino"""
    fig, ax = plt.subplots()
    ax.set_xlabel("Episódio")
    ax.set_ylabel("Taxa de vitória")

    wins_t = torch.tensor(episode_wins, dtype=torch.float)
    if len(wins_t) >= WINDOW:
        means = wins_t.unfold(0, WINDOW, 1).mean(1)
        episodes = range(WINDOW, len(wins_t) + 1)
        ax.plot(episodes, means.numpy(), label="Treino")

    eval_episodes = [EVAL_EVERY * (i + 1) for i in range(len(eval_win_rates))]
    ax.plot(eval_episodes, eval_win_rates, label="Avaliação")
    ax.legend()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig.savefig(os.path.join(RESULTS_DIR, "win_rate.png"))
    plt.close(fig)


def plot_loss(episode_losses):
    """Salva um gráfico média móvel dos últimos WINDOW episódios da loss ao longo do treino"""
    fig, ax = plt.subplots() 
    ax.set_xlabel("Episódios")
    ax.set_ylabel("Loss")

    losses_t = torch.tensor(episode_losses, dtype=torch.float)
    if len(losses_t) >= WINDOW:
        means = losses_t.unfold(0, WINDOW, 1).mean(1)
        episodes = range(WINDOW, len(losses_t) + 1)
        ax.plot(episodes, means.numpy())

    fig.savefig(os.path.join(RESULTS_DIR, "loss.png"))
    plt.close(fig)


def record_video():
    """Salva um vídeo de um jogo de exemplo da melhor política encontrada pelo treinamento"""
    checkpoint = torch.load(os.path.join(CHECKPOINTS_DIR, "best.pth"), map_location=device)
    policy_net.load_state_dict(checkpoint["policy_net"])

    video_env = RecordVideo(
        MinesweeperEnv(render_mode="rgb_array"),
        video_folder=os.path.join(RESULTS_DIR, "videos"),
        episode_trigger=lambda episode: True,
        name_prefix="best_policy"
    )

    observation, info = video_env.reset(seed=VIDEO_SEED)
    done = False
    while not done:
        state = torch.tensor(observation, device=device).unsqueeze(0)
        action = greedy_action(state)
        observation, reward, terminated, truncated, info = video_env.step(action.item())
        done = terminated or truncated

    video_env.close()


def main():
    start_time = time.time()
    print(f"Dispositivo: {device}")
    best_win_rate = 0.0
    evals_without_improvement = 0
    episode_wins = []
    episode_losses = []
    eval_win_rates = []
    average_reward = 0.0

    for i_episode in range(NUM_EPISODES):
        # Inicializa o ambiente e obtém o estado inicial
        observation, info = env.reset(seed=SEED if i_episode == 0 else None)
        state = torch.tensor(observation, device=device).unsqueeze(0)
        losses = []

        for _ in count():
            action = epsilon_greedy_action(state)
            observation, reward, terminated, truncated, info = env.step(action.item())
            average_reward += reward / WINDOW
            reward = torch.tensor([reward], device=device)
            done = terminated or truncated

            if terminated:
                next_state = None
            else:
                next_state = torch.tensor(observation, device=device).unsqueeze(0)

            # Guarda a transição na memória
            memory.push(state, action, next_state, reward)

            # Passa para o próximo estado
            state = next_state

            # Um passo de otimização
            loss = optimize_model()
            if loss is not None:
                losses.append(loss)

            # Atualização da rede alvo
            target_net_state_dict = target_net.state_dict()
            policy_net_state_dict = policy_net.state_dict()
            for key in policy_net_state_dict:
                target_net_state_dict[key] = policy_net_state_dict[key] * TAU + target_net_state_dict[key] * (1 - TAU)
            target_net.load_state_dict(target_net_state_dict)

            if done:
                episode_wins.append(float(info["win"]))
                episode_losses.append(torch.stack(losses).mean().item() if losses else float("nan"))
                break

        if (i_episode + 1) % WINDOW == 0:
            win_rate = sum(episode_wins[-WINDOW:]) / WINDOW
            print(f"Episódio {i_episode + 1}: recompensa média = {average_reward:.2f}; taxa de vitória = {win_rate:.1%}")
            average_reward = 0.0

        if (i_episode + 1) % EVAL_EVERY == 0:
            eval_win_rate = evaluate()
            eval_win_rates.append(eval_win_rate)
            print(f"Episódio {i_episode + 1}: avaliação = {eval_win_rate:.1%}")

            if eval_win_rate > best_win_rate:
                best_win_rate = eval_win_rate
                evals_without_improvement = 0
                # Salvar pesos atuais da policy net do melhor modelo
                os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
                checkpoint = {
                    "policy_net": policy_net_state_dict,
                    "episode": i_episode + 1,
                    "eval_win_rate": eval_win_rate
                }
                torch.save(checkpoint, os.path.join(CHECKPOINTS_DIR, "best.pth"))
            else:
                evals_without_improvement += 1
                # Parada antecipada se a taxa de vitória não superar a melhor em PATIENCE avaliações seguidas
                if evals_without_improvement >= PATIENCE:
                    print(f"Parada antecipada: {PATIENCE} avaliações seguidas sem melhora")
                    break

    end_time = time.time()
    print("Treino concluído")
    elapsed_time = end_time - start_time    # segundos
    minutes, seconds = divmod(int(round(elapsed_time)), 60)
    print(f"Tempo de treinamento: {minutes:02d} min {seconds:02d} s")
    plot_wins(episode_wins, eval_win_rates)
    plot_loss(episode_losses)
    if best_win_rate > 0:   # garantir que os pesos foram salvos
        record_video()


if __name__ == "__main__":
    main()