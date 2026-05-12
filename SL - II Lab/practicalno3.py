import numpy as np

# Take user input
j = int(input("Enter number (0-9) = "))

# Step activation function
step_function = lambda x: 1 if x >= 0 else 0

# Training data
training_data = [
    {'input': [1,1,0,0,0,0], 'label':1},
    {'input': [1,1,0,0,0,1], 'label':0},
    {'input': [1,1,0,0,1,0], 'label':1},
    {'input': [1,1,0,0,1,1], 'label':0},
    {'input': [1,1,0,1,0,0], 'label':1},
    {'input': [1,1,0,1,0,1], 'label':0},
    {'input': [1,1,0,1,1,0], 'label':1},
    {'input': [1,1,0,1,1,1], 'label':0},
    {'input': [1,1,1,0,0,0], 'label':1},
    {'input': [1,1,1,0,0,1], 'label':0}
]

# Initial weights
weights = np.array([0,0,0,0,0,1], dtype=int)

# Training process
for data in training_data:

    input_data = np.array(data['input'])

    label = data['label']

    # Calculate output
    output = step_function(np.dot(input_data, weights))

    # Calculate error
    error = label - output

    # Update weights
    weights += input_data * error

# Convert user input into binary
input_data = np.array(
    [int(x) for x in list('{0:06b}'.format(j))]
)

# Final prediction
result = 'odd' if step_function(np.dot(input_data, weights)) == 0 else 'even'

# Display result
print(j, "is", result)