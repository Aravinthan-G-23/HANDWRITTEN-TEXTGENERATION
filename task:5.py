from IPython import get_ipython
from IPython.display import display
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense, Conv2D, MaxPooling2D
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping
train = pd.read_csv('/content/train.csv')
test = pd.read_csv('/content/test.csv')

print(train['!'].unique())

train_data = train[train['!'].isin(classes)].reset_index(drop=True)
     

if train_data.empty:
    print("train_data is empty. Check the values in the '!' column and the 'classes' list.")
else:
    train_data.sample(5)
    
test['!'].unique()

len(classes)
train_data = train[train['!'].isin(classes)].reset_index(drop=True)
     

test_data = test[test['!'].isin(classes)].reset_index(drop=True)
     

if test_data.empty:
    print("test_data is empty. No samples can be drawn.")
else:
    # If not empty, proceed with sampling
    display(test_data.sample(5))
data_test = test_data.sample(frac=1, random_state=42)
validation_split = 0.2
validation_size = int(len(data_test) * validation_split)

validation_data = data_test[:validation_size]
print(validation_data.shape)
print(test_data.shape)
print(train_data.shape)
     
def format_fitur(data):
    fitur = data.drop(columns='!')
    data_fitur = fitur.astype(int)/255.0 # change the scale the value between 0 to 1
    train_fitur = np.array(data_fitur)
    X = train_fitur.reshape(-1, 40, 40, 1) # reformat the shape so it will fit the model

    return X

def format_label(data):
    label = data['!']
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(label) # turn the label into numeric value

    return y

X_train = format_fitur(train_data)
y_train = format_label(train_data)
     

X_valid = format_fitur(validation_data)
y_valid = format_label(validation_data)
     

X_test = format_fitur(test_data)
y_test = format_label(test_data)
     

X_test.shape
model = Sequential()


model.add(layers.Input(shape=(40, 40, 1)))
model.add(layers.Conv2D(32, (3, 3), activation='relu', kernel_regularizer=l2(0.001)))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Conv2D(64, (3, 3), activation='relu', kernel_regularizer=l2(0.001)))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Conv2D(128, (3, 3), activation='relu', kernel_regularizer=l2(0.001)))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Flatten())
model.add(layers.Dense(256, activation='relu'))
model.add(tf.keras.layers.Dropout(0.2))
model.add(layers.Dense(26, activation='softmax')) # the output is 26 same as the number of the alphabet

model.compile(optimizer=tf.optimizers.Adam(),
              loss='sparse_categorical_crossentropy', # used because the number of the output more than 2
              metrics=['accuracy'])

model.summary()


early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

batch_size = 32
validation_steps = max(1, len(X_valid) // batch_size)
history = model.fit(
    X_train,
    y_train,
    epochs=20,
    validation_data=(X_valid, y_valid),
    batch_size=batch_size,
    verbose=1,
    validation_steps=validation_steps,
    callbacks=[early_stopping]
)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.show()

predict = model.predict(X_test)
test_loss, test_acc = model.evaluate(X_test, y_test)
plot_number = 1

for i in np.random.randint(0, len(X_test)+1, 3):
    plt.subplot(1, 3, plot_number)
    plt.grid(False)
    plt.imshow(X_test[i], cmap=plt.cm.binary) # change the test data into image
    plt.title(f"Predict: {classes[np.argmax(predict[i])]} | Actual: {classes[y_test[i]]}")

    plt.tight_layout(pad=1.0)
    plot_number += 1

plt.show()
     

