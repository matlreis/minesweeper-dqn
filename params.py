BATCH_SIZE = 128   # transições amostradas do replay buffer a cada passo de otimização
GAMMA = 0.99       # fator de desconto
EPS_START = 0.9    # valor inicial de epsilon
EPS_END = 0.01     # valor final de epsilon
EPS_DECAY = 2500   # taxa de decaimento exponencial de epsilon, em passos
TAU = 0.005        # taxa de atualização da rede alvo
LR = 3e-4          # taxa de aprendizado do otimizador AdamW

NUM_EPISODES = 5000      # episódios de treino
MEMORY_CAPACITY = 10000  # capacidade do replay buffer
WINDOW = 100             # número de passos considerados na média
SEED = 0

UNREVEALED = 9     # canal da observação que indica células não reveladas
MASK_VALUE = -1e9  # Q-valor atribuído a ações inválidas (células reveladas)

RESULTS_DIR = "results"  # pasta onde os resultados são salvos