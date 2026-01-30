from sklearn.model_selection import train_test_split

def generate_splits(indices, test_ratio, random_state):
    """Loads dataset from a directory and splits it into training, validation, and test sets."""
    # Split data into training and a temporary set
    train_indices, test_indices = train_test_split(indices, test_size=test_ratio, random_state=random_state)
    return train_indices, test_indices
