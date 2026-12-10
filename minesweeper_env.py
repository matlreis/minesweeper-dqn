from typing import Optional
import numpy as np
import gymnasium as gym


class MinesweeperEnv(gym.Env):
    metadata = {
        "render_modes": ["human", "ansi", "rgb_array"],
        "render_fps": 4,
    }

    def __init__(self, size: int = 9, n_mines: int = 10, render_mode: Optional[str] = None):
        # Tamanho do tabuleiro (9x9 por padrão) e número de minas
        self.size = size
        self.n_mines = n_mines

        # Inicialização de variáveis internas
        self._mines = np.zeros((size, size), dtype=bool)       # True onde há mina
        self._revealed = np.zeros((size, size), dtype=bool)    # True onde há célula revelada
        self._counts = np.zeros((size, size), dtype=np.uint8)  # Contagens de minas vizinhas
        self._first_click = True                               # Flag de primeiro clique
        self._won = False                                      # Flag de resultado do jogo

        # Para cada célula do tabuleiro, o agente observa sua classe (0, 1, ..., 8, não revelada) no formato one-hot
        self.observation_space = gym.spaces.Box(0, 1, shape=(10, size, size), dtype=bool)

        # Uma ação possível para cada célula do tabuleiro (clicar na célula)
        self.action_space = gym.spaces.Discrete(size * size)

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        # Estados para visualização
        self._last_action: Optional[tuple[int, int]] = None
        self._exploded = False    # indica se o último clique foi em uma mina
        self._steps = 0

        # Constantes de renderização
        self.cell_size = 40
        self.header = 40    # cabeçalho com informações do estado atual
        self.window = None
        self.clock = None

    def _get_obs(self):
        """Converte o estado interno para o formato de observação"""
        obs = np.zeros((10, self.size, self.size), dtype=bool)
        for k in range(9):
            obs[k] = self._revealed & (self._counts == k)
        obs[9] = ~self._revealed
        return obs

    def _get_info(self):
        """Informações auxiliares para avaliação: quantidade de células reveladas e resultado do jogo"""
        return {"revealed": int(self._revealed.sum()), "win": self._won}

    def _neighbors(self, y, x):
        """Retorna as coordenadas dos vizinhos que estão dentro do tabuleiro"""
        neighbors = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dy, dx) != (0, 0) and 0 <= y + dy < self.size and 0 <= x + dx < self.size:
                    neighbors.append((y + dy, x + dx))
        return neighbors

    def _place_mines(self, safe_cell: int):
        """Sorteia as minas (excluindo a célula clicada) e calcula os números"""
        candidates = [i for i in range(self.size * self.size) if i != safe_cell]
        chosen = self.np_random.choice(candidates, size=self.n_mines, replace=False)
        self._mines.flat[chosen] = True
        for y in range(self.size):
            for x in range(self.size):
                self._counts[y, x] = sum(self._mines[ny, nx] for ny, nx in self._neighbors(y, x))

    def _reveal(self, y, x):
        """Revela uma célula. Se nenhum dos vizinhos for uma mina, eles também são revelados"""
        if self._revealed[y, x] or self._mines[y, x]:
            return
        self._revealed[y, x] = True
        if self._counts[y, x] == 0:
            for ny, nx in self._neighbors(y, x):
                self._reveal(ny, nx)

    def action_masks(self):
        """Máscara de ações válidas (células não reveladas)."""
        return (~self._revealed).flatten()

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)

        self._mines[:] = False  # as minas são sorteadas apenas após o primeiro clique
        self._revealed[:] = False
        self._counts[:] = 0
        self._first_click = True
        self._won = False
        self._last_action = None
        self._exploded = False
        self._steps = 0

        if self.render_mode == "human":
            self._render_frame()

        return self._get_obs(), self._get_info()

    def step(self, action):
        y, x = divmod(int(action), self.size)  # Converte o índice da ação nas coordenadas da célula
        terminated = False
        reward = 0.0
        self._last_action = (y, x)
        self._exploded = False
        self._steps += 1

        # Se for o primeiro clique, sorteia as minas
        if self._first_click:
            self._place_mines(safe_cell=int(action))
            self._first_click = False

        # Se uma mina for clicada, o episódio termina em derrota
        if self._mines[y, x]:
            self._exploded = True
            terminated = True

        # Se o clique for seguro, a célula é revelada
        else:
            self._reveal(y, x)

            # Se todas as células seguras foram reveladas, o episódio termina em vitória
            if self._revealed.sum() == self.size * self.size - self.n_mines:
                terminated = True
                self._won = True
                reward = 1.0

        truncated = False  # um episódio nunca é truncado nesse ambiente

        if self.render_mode == "human":
            self._render_frame()

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def render(self):
        """
        Exibe o estado atual do tabuleiro conforme `self.render_mode` definido
        na inicialização do `env`. No modo `human`, as funções `step` e `reset` 
        já tratam a visualização. Se o modo for `None`, `render` retorna `None`.
        """
        if self.render_mode == "ansi":
            return self._render_text()
        elif self.render_mode == "rgb_array":
            return self._render_frame()

    def _render_text(self):
        pass 

    def _render_frame(self):
        pass

    def close(self):
        if self.window is not None:
            import pygame
            pygame.display.quit()
            pygame.quit()
            self.window = None
