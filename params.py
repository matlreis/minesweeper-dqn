BATCH_SIZE = 128   # transições amostradas do replay buffer a cada passo de otimização
GAMMA = 0.99       # fator de desconto
EPS_START = 0.9    # valor inicial de epsilon
EPS_END = 0.01     # valor final de epsilon
EPS_DECAY = 2500   # taxa de decaimento exponencial de epsilon, em passos
TAU = 0.005        # taxa de atualização da rede alvo
LR = 3e-4          # taxa de aprendizado do otimizador AdamW

NUM_EPISODES = 50000     # número máximo de episódios de treino
PATIENCE = 15            # avaliações seguidas sem melhora para interromper o treino
MEMORY_CAPACITY = 10000  # capacidade do replay buffer
WINDOW = 100             # número de episódios considerados na média
SEED = 0

EVAL_EVERY = 200   # a cada quantos episódios de treino a avaliação é feita
EVAL_GAMES = 500   # número de jogos por avaliação
EVAL_SEED = 1      # semente do primeiro jogo de avaliação

REWARD_WIN = 100     # recompensa por ganhar um jogo
REWARD_SAFE = 1      # recompensa por clicar em uma célula logicamente segura
PENALTY_UNSAFE = 10  # penalidade máxima ao clicar em uma célula não segura quando existe uma segura

UNREVEALED = 9     # canal da observação que indica células não reveladas
MASK_VALUE = -1e9  # Q-valor atribuído a ações inválidas (células reveladas)

VIDEO_SEED = EVAL_GAMES + 1 # semente inédita do jogo gravado

RESULTS_DIR = "results"  # pasta onde os resultados são salvos
CHECKPOINTS_DIR = "checkpoints" # pasta onde os checkpoints do modelo são salvos