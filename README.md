# minesweeper-dqn
Agente de aprendizado por reforço (DQN) que aprende a jogar Campo Minado 9x9 com 10 minas.

## Manual do Usuário
Para executar a aplicação, primeiramente clone o repositório e [instale o gerenciador de pacotes e projetos uv](https://docs.astral.sh/uv/getting-started/installation/). Em seguida, no diretório do repositório local, execute `uv sync` para criar um ambiente virtual e instalar nele as dependências do projeto. Por fim, para treinar um agente, execute `uv run train.py` no mesmo diretório.

Ao fim do treinamento, gráficos da taxa de vitória e da perda em função dos episódios são gerados na pasta `results/`, e um vídeo ilustrando a melhor política pode ser visualizado em `results/videos/`.