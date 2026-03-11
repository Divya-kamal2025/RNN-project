
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Input text
text = "i like machine learning"

# Tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])
tokens = tokenizer.texts_to_sequences([text])[0]

# Create input-output pairs
X, y = [], []
for i in range(1, len(tokens)):
    X.append(tokens[:i])
    y.append(tokens[i])

X = pad_sequences(X)
y = np.array(y)
# Build RNN model
model = Sequential()
model.add(Embedding(len(tokenizer.word_index) + 1, 8, input_length=X.shape[1]))
model.add(SimpleRNN(16))
model.add(Dense(len(tokenizer.word_index) + 1, activation='softmax'))

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam')

# Train model
model.fit(X, y, epochs=200, verbose=0)
# Predict next word
seed_text = "i like"
seq = tokenizer.texts_to_sequences([seed_text])
seq = pad_sequences(seq, maxlen=X.shape[1])

prediction = model.predict(seq, verbose=0)
predicted_index = np.argmax(prediction)

for word, index in tokenizer.word_index.items():
    if index == predicted_index:
        print("Next word:", word)

