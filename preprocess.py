import glob
import pickle
from music21 import converter, instrument, note, chord

# Load MIDI files
midi_files = glob.glob("data/midi_songs/*.mid")

notes = []

for file in midi_files:
    midi = converter.parse(file)
    parts = instrument.partitionByInstrument(midi)
    if parts:  # If instrument parts exist
        notes_to_parse = parts.parts[0].recurse()
    else:
        notes_to_parse = midi.flat.notes

    for element in notes_to_parse:
        if isinstance(element, note.Note):
            notes.append(str(element.pitch))
        elif isinstance(element, chord.Chord):
            notes.append('.'.join(str(n) for n in element.normalOrder))

# Save notes
with open("notes.pkl", "wb") as f:
    pickle.dump(notes, f)

print(f"Total notes/chords: {len(notes)}")
