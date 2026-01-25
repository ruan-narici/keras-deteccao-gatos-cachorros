# 🐾 **Keras Detecção Gatos/Cachorros: Classificador Leve MobileNetV2**

## ✨ Visão Geral do Projeto

Este repositório contém uma solução de **Visão Computacional** para a classificação binária de imagens entre as classes **Gato** (`Cat`) e **Cachorro** (`Dog`).

O projeto utiliza a técnica de **Transfer Learning** sobre a arquitetura leve e eficiente **MobileNetV2**, garantindo um excelente equilíbrio entre **alta precisão e velocidade de inferência**, ideal para implantação em ambientes com restrição de recursos.

## 🏗️ Estrutura do Repositório

A arquitetura de arquivos segue o padrão de projetos de Deep Learning, facilitando a organização dos dados e a execução:

```
keras_deteccao_gatos_cachorros/
├── data/                      # Imagens para teste/inferência (ex: 01.jpeg, 02.jpeg...)
├── train/                     # Diretório de treinamento (Imagens de Gatos e Cachorros)
│   ├── Cat/                   # Dados de Gatos
│   └── Dog/                   # Dados de Cachorros
├── .gitignore                 # Arquivo para ignorar pastas e arquivos grandes (ex: .keras)
├── modelo_gato_cachorro_mobilenet.keras # Modelo treinado salvo (Output)
├── requirements.txt           # Lista de dependências Python
├── run.py                     # Script de inferência e teste interativo
└── train.py                   # Script de Treinamento (Transfer Learning e Fine-Tuning)
```

## 🛠️ Configuração e Instalação

### Pré-requisitos

Certifique-se de ter o Python instalado.

### 1\. Clonar o Repositório

```bash
git clone https://github.com/ruan-narici/keras-deteccao-gatos-cachorros.git
cd keras_deteccao_gatos_cachorros
```

### 2\. Instalar Dependências

Utilize o arquivo `requirements.txt` para instalar todas as bibliotecas necessárias (TensorFlow, Keras, NumPy, Matplotlib):

```bash
pip install -r requirements.txt
```

## ⚙️ Uso do Projeto

### 1\. Treinamento do Modelo (`train.py`)

O script `train.py` realiza o **Transfer Learning em duas fases**: Aquecimento (treino da nova cabeça) e Ajuste Fino (*Fine-Tuning*).

**Instrução:**

1.  Garanta que suas imagens de treinamento estejam nas pastas `train/Cat/` e `train/Dog/`.
2.  Execute o script:

<!-- end list -->

```bash
python train.py
```

**Saída:**
O modelo treinado será salvo automaticamente no arquivo **`modelo_gato_cachorro_mobilenet.keras`**.

### 2\. Teste Interativo (Inferência via `run.py`)

O script `run.py` carrega o modelo salvo e permite que você teste imagens interativamente a partir da linha de comando.

**Instrução:**

1.  Coloque as imagens de teste na pasta `data/`.
2.  Execute o script:

<!-- end list -->

```bash
python run.py
```

O script irá listar as imagens disponíveis na pasta `data/`, solicitar que você selecione uma por número, fazer a previsão e exibir o resultado visualmente com a porcentagem de confiança.

## 🧠 Detalhes da Implementação (MobileNetV2)

A escolha do MobileNetV2 é estratégica para este projeto. Suas **Convolution Blocks Separadas por Profundidade** (Depthwise Separable Convolutions) reduzem o número de parâmetros e a complexidade computacional, tornando o modelo:

  * **Rápido:** Ideal para inferência em tempo real.
  * **Leve:** Possui um tamanho de arquivo menor em comparação com redes mais antigas (como VGG ou ResNet).

-----

## 🤝 Contribuições

Sinta-se à vontade para contribuir\! Sugestões para melhorias, como otimização do *Fine-Tuning*, adição de métricas, ou integração com uma API de *deployment* são muito bem-vindas. Abra uma *Issue* ou envie um *Pull Request*..