import pickle
import numpy as np
import os


home_dir = os.path.expanduser("~")
demonstration_dir_relative_path = os.path.join(home_dir, "DEMONSTRATION-OUTPUTS/2025-03-24/2025-03-24T20-58-17.646Z_92726_jack-object-manipulation-demonstrations_demonstration/gripper_widths.pkl")

# Open the pickle file in read-binary mode
values = []
with open(demonstration_dir_relative_path, 'rb') as file:
    while True:
        try:
            val = pickle.load(file)
            values.append(val)
        except EOFError:
                break

# Set NumPy to print the entire array
np.set_printoptions(threshold=np.inf)

# Print the data
print(values)
