from keras.preprocessing.image import ImageDataGenerator
from keras.applications import MobileNetV2
from keras.models import Model
from keras.layers import Dense, Dropout, GlobalAveragePooling2D
from keras.optimizers import Adam
import os

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
TRAINING_DIR = 'train/' 

if not all(os.path.isdir(os.path.join(TRAINING_DIR, c)) for c in ['Cat', 'Dog']):
    print(f"### Certifique-se de que as pastas 'Cat' e 'Dog' existem dentro de '{TRAINING_DIR}' ###")
    exit()

datagen = ImageDataGenerator(
    rescale=1./255, 
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2 
)

train_generator = datagen.flow_from_directory(
    TRAINING_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

validation_generator = datagen.flow_from_directory(
    TRAINING_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

base_model = MobileNetV2(
    weights='imagenet', 
    include_top=False, 
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
)
base_model.trainable = False


x = base_model.output
x = GlobalAveragePooling2D()(x) 
x = Dense(128, activation='relu')(x) 
x = Dropout(0.5)(x) 
predictions = Dense(train_generator.num_classes, activation='softmax')(x) 

model = Model(inputs=base_model.input, outputs=predictions)


print("\n### Fase 1: Treinamento da Camada de Classificação ###")
model.compile(
    optimizer='adam', 
    loss='categorical_crossentropy', 
    metrics=['accuracy']
)

history = model.fit(
    train_generator,
    epochs=10, 
    validation_data=validation_generator
)

print("\n### Fase 2: Ajuste Fino ###")
base_model.trainable = True
fine_tune_at = len(base_model.layers) - 50 

for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5), 
    loss='categorical_crossentropy', 
    metrics=['accuracy']
)

history_fine = model.fit(
    train_generator,
    epochs=10, 
    validation_data=validation_generator
)

print("############################")
print("Salvando o modelo treinado...")
model.save('modelo_gato_cachorro_mobilenet.keras') 
print("Modelo salvo com sucesso!")
print("############################")