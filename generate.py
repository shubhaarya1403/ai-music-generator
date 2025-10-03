import numpy as np
from keras.models import load_model
from tensorflow.keras.utils import to_categorical
from music21 import stream, note, chord
import pickle
import random

# Load notes
with open("notes.pkl", "rb") as f:
    notes = pickle.load(f)

pitchnames = sorted(set(notes))
n_vocab = len(pitchnames)
note_to_int = {note: number for number, note in enumerate(pitchnames)}
int_to_note = {number: note for number, note in enumerate(pitchnames)}

# Load model
model = load_model("models/lstm_music.h5")

# Prepare a random seed
sequence_length = 100
start = np.random.randint(0, len(notes) - sequence_length - 1)
pattern = notes[start:start + sequence_length]
pattern = [note_to_int[n] for n in pattern]

# Generate notes
prediction_output = []
for note_index in range(500):
    input_pattern = np.reshape(pattern, (1, len(pattern), 1))
    input_pattern = input_pattern / float(n_vocab)

    prediction = model.predict(input_pattern, verbose=0)
    index = np.argmax(prediction)
    result = int_to_note[index]
    prediction_output.append(result)

    pattern.append(index)
    pattern = pattern[1:]

# Convert to MIDI
output_notes = []
for pattern in prediction_output:
    if '.' in pattern or pattern.isdigit():
        notes_in_chord = pattern.split('.')
        notes_in_chord = [note.Note(int(n)) for n in notes_in_chord]
        new_chord = chord.Chord(notes_in_chord)
        output_notes.append(new_chord)
    else:
        new_note = note.Note(pattern)
        output_notes.append(new_note)

midi_stream = stream.Stream(output_notes)
midi_stream.write('midi', fp='outputs/generated_music.mid')
print("Music generated successfully!")
