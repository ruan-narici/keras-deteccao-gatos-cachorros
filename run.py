import numpy as np
from keras.preprocessing import image
from keras.models import load_model
import matplotlib.pyplot as plt
import os


try:
    loaded_model = load_model("modelo_gato_cachorro_mobilenet.keras")
    print("Modelo carregado com sucesso!")
except Exception as e:
    print(f"Erro ao carregar o modelo: {e}")
    exit()

IMG_SIZE = (224, 224)
CLASS_NAMES = ["Cat", "Dog"]

def predict_new_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) 
    img_array = np.expand_dims(img_array, axis=0)

    processed_img = img_array / 255.0
    predictions = loaded_model.predict(processed_img)
    predicted_class_index = np.argmax(predictions[0])
    predicted_class = CLASS_NAMES[predicted_class_index]
    confidence = predictions[0][predicted_class_index] * 100
    return predicted_class, confidence, img

images = os.listdir(os.path.realpath("data"))
condition = True

while condition:
  print("Digite o número da imagem que você deseja analisar:")
  for idx, img in enumerate(images):
    print(f"Número: {idx} - Imagem: {img}")

  try:
    img_idx = int(input())
    print(f"Você selecionou a imagem *{images[img_idx]}*")

    caminho_da_imagem = f"data/{images[img_idx]}"
    classe, confianca, imagem_carregada = predict_new_image(caminho_da_imagem)
    plt.imshow(imagem_carregada)
    plt.title(f"Previsão: {classe} ({confianca:.4f}%)")
    plt.axis("off")
    plt.show()

    print("Você deseja repetir?")
    print("1 - SIM | 2 - NÃO")
    repeating = int(input())

    while repeating != 1 and repeating != 2:
      print(f"Opção *{repeating}* inválida! Tente novamente!")
      print("Você deseja repetir?")
      print("1 - SIM | 2 - NÃO")
      repeating = int(input())
    if repeating == 1:
      continue
    elif repeating == 2:
      condition = False
  except Exception as e:
    print(f"Erro! Tente novamente! {e}")
    continue
