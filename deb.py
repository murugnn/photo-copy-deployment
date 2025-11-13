import numpy as np

data = np.load("sface_encodings.npz", allow_pickle=True)

print("Keys:", data.files)

filenames = data["filenames"]
encodings = data["encodings"]
genders = data["genders"]

print("\nLengths:")
print("filenames =", len(filenames))
print("encodings =", len(encodings))
print("genders   =", len(genders))

# Show mismatched entries
if len(filenames) != len(encodings) or len(encodings) != len(genders):
    print("\n❌ MISMATCH DETECTED — Showing first 10 entries:")
    for i in range(10):
        print(i, type(filenames[i]), type(encodings[i]), type(genders[i]))

# If huge mismatch, inspect last entries
print("\nLast filename:", filenames[-1])
print("Last encoding type:", type(encodings[-1]))
print("Last gender:", genders[-1])
