from typing import Optional
import numpy as np
import gymnasium as gym

from params import REWARD_WIN, REWARD_SAFE, PENALTY_UNSAFE
from solver import mine_probabilities


# Códigos de escape ANSI usados no modo de renderização "ansi"
ANSI_RESET = "\033[0m"           # volta à formatação padrão do terminal
ANSI_MINE = "\033[90m"           # cinza: mina ainda escondida do agente
ANSI_EXPLODED = "\033[1;97;41m"  # negrito, branco sobre fundo vermelho: mina clicada
ANSI_NUMBERS = {                 # uma cor por contagem de minas vizinhas
    1: "\033[94m",  # azul
    2: "\033[32m",  # verde
    3: "\033[91m",  # vermelho
    4: "\033[34m",  # azul escuro
    5: "\033[31m",  # vermelho escuro
    6: "\033[36m",  # ciano
    7: "\033[35m",  # magenta
    8: "\033[37m",  # cinza claro
}

# Cores RGB usadas nos modos de renderização "rgb_array" e "human"
COLOR_BACKGROUND = (255, 255, 255)
COLOR_TEXT = (0, 0, 0)
COLOR_GRID = (120, 120, 120)
COLOR_HIDDEN = (180, 180, 180)
COLOR_REVEALED = (235, 235, 235)
COLOR_MINE = (0, 0, 0)
COLOR_EXPLODED = (220, 40, 40)
COLOR_LAST_ACTION = (30, 100, 230)
COLOR_NUMBERS = {
    1: (0, 0, 255),
    2: (0, 128, 0),
    3: (255, 0, 0),
    4: (0, 0, 128),
    5: (128, 0, 0),
    6: (0, 128, 128),
    7: (128, 0, 128),
    8: (80, 80, 80),
}


class MinesweeperEnv(gym.Env):
    metadata = {
        "render_modes": ["human", "ansi", "rgb_array"],
        "render_fps": 2,
    }

    def __init__(self, size: int = 9, n_mines: int = 10, render_mode: Optional[str] = None):
        # Tamanho do tabuleiro e número de minas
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

        # Constantes do pygame
        self.cell_size = 80
        self.header = 80    # altura do cabeçalho
        self.window = None
        self.clock = None
        self.font_header = None
        self.font_cell = None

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

        # Se não for o primeiro clique, avalia a escolha e incrementa a recompensa
        if not self._first_click:
            probabilities = mine_probabilities(self._revealed, self._counts, self.n_mines)
            p_mine = float(probabilities[y, x])

            # Se o clique é logicamente seguro
            if p_mine == 0:
                reward += REWARD_SAFE

            # Se o clique não for seguro e existir um que é seguro
            elif (probabilities[~self._revealed] == 0).any():
                reward -= PENALTY_UNSAFE * p_mine

        # Se não for o primeiro clique, avalia a escolha e incrementa a recompensa
        if not self._first_click:
            probabilities = mine_probabilities(self._revealed, self._counts, self.n_mines)
            p_mine = float(probabilities[y, x])

            # Se o clique é logicamente seguro
            if p_mine == 0:
                reward += REWARD_SAFE

            # Se o clique não for seguro e existir um que é seguro
            elif (probabilities[~self._revealed] == 0).any():
                reward -= PENALTY_UNSAFE * p_mine

        # Se for o primeiro clique, sorteia as minas
        else:
            self._place_mines(safe_cell=int(action))
            self._first_click = False

        # Se uma mina for clicada, o episódio termina em derrota
        if self._mines[y, x]:
            self._exploded = True
            terminated = True

        # Se a célula não for uma mina, ela é revelada
        else:
            self._reveal(y, x)

            # Se todas as células seguras foram reveladas, o episódio termina em vitória
            if self._revealed.sum() == self.size * self.size - self.n_mines:
                terminated = True
                self._won = True
                reward += REWARD_WIN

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

    def _cell_symbol(self, y, x):
        """Retorna o símbolo (colorido com ANSI) que representa a célula (y, x)
        no modo `ansi`."""
        if self._mines[y, x]:
            if self._exploded and self._last_action == (y, x):
                return f"{ANSI_EXPLODED}X{ANSI_RESET}"
            return f"{ANSI_MINE}*{ANSI_RESET}"

        # Célula segura ainda não revelada
        if not self._revealed[y, x]:
            return "■"

        # Célula revelada
        count = int(self._counts[y, x])
        if count == 0:
            return "·"  # células sem minas vizinhas representadas como um ponto
        return f"{ANSI_NUMBERS[count]}{count}{ANSI_RESET}"

    def _header_fields(self):
        """Retorna os campos do cabeçalho do estado atual do tabuleiro: passo, 
        última ação, células reveladas e situação do episódio."""
        if self._won:
            status = "Vitória"
        elif self._exploded:
            status = "Derrota"
        else:
            status = "Em andamento"
        action = "-" if self._last_action is None else f"({self._last_action[0]}, {self._last_action[1]})"
        n_safe = self.size * self.size - self.n_mines
        return [
            f"Passo {self._steps}",
            f"Ação: {action}",
            f"Reveladas: {int(self._revealed.sum())}/{n_safe}",
            status,
        ]

    def _render_text(self):
        """Retorna uma string com o cabeçalho do passo atual e o tabuleiro."""
        lines = [
            " | ".join(self._header_fields()),
            "   " + "".join(f"{x:^3}" for x in range(self.size)),  # índices das colunas
        ]

        for y in range(self.size):
            row = f"{y:>2} "    # índice da linha
            for x in range(self.size):
                symbol = self._cell_symbol(y, x)
                # A célula da última ação é destacada entre colchetes
                row += f"[{symbol}]" if self._last_action == (y, x) else f" {symbol} "
            lines.append(row)

        return "\n".join(lines)

    def _render_frame(self):
        """Desenha o tabuleiro com pygame. No modo `human`, exibe o frame na 
        janela e, no modo `rgb_array`, retorna o frame como ndarray (altura, 
        largura, 3)."""
        import pygame

        cs = self.cell_size
        width, height = self.size * cs, self.header + self.size * cs

        # Os recursos do pygame são criados apenas no primeiro frame
        if self.font_header is None:
            pygame.font.init()
            self.font_header = pygame.font.Font(None, 48)
            self.font_cell = pygame.font.Font(None, 56)
        if self.window is None and self.render_mode == "human":
            pygame.display.init()
            pygame.display.set_caption("Campo Minado 9x9")
            self.window = pygame.display.set_mode((width, height))
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((width, height))
        canvas.fill(COLOR_BACKGROUND)

        fields = self._header_fields()
        line_height = self.font_header.get_linesize()
        for i, line in enumerate((" | ".join([fields[0], fields[1], fields[3]]), fields[2])):
            canvas.blit(self.font_header.render(line, True, COLOR_TEXT), (8, 6 + i * line_height))

        for y in range(self.size):
            for x in range(self.size):
                rect = pygame.Rect(x * cs, self.header + y * cs, cs, cs)
                is_last_action = self._last_action == (y, x)

                if self._exploded and is_last_action:
                    background = COLOR_EXPLODED
                elif self._revealed[y, x]:
                    background = COLOR_REVEALED
                else:
                    background = COLOR_HIDDEN
                pygame.draw.rect(canvas, background, rect)
                pygame.draw.rect(canvas, COLOR_GRID, rect, width=1)

                if self._mines[y, x]:
                    pygame.draw.circle(canvas, COLOR_MINE, rect.center, cs // 5)
                elif self._revealed[y, x] and self._counts[y, x] > 0:
                    count = int(self._counts[y, x])
                    text = self.font_cell.render(str(count), True, COLOR_NUMBERS[count])
                    canvas.blit(text, text.get_rect(center=rect.center))

                if is_last_action:
                    pygame.draw.rect(canvas, COLOR_LAST_ACTION, rect, width=3)

        if self.render_mode == "human":
            self.window.blit(canvas, (0, 0))
            pygame.event.pump()  # processa os eventos da janela para que o sistema não a considere travada
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        else:
            # Transforma os índices do canvas no formato (x, y) para (y, x, 3)
            return np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))

    def close(self):
        if self.render_mode == "rgb_array" or self.render_mode == "human":
            import pygame
            pygame.display.quit()
            pygame.quit()
            self.window = None
            self.clock = None
            self.font_header = None
            self.font_cell = None
