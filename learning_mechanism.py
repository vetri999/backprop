def compute_loss(predicted, actual):
    raise NotImplementedError("Loss computation is yet to be implemented.")


if __name__ == "__main__":
    predicted = [
        [2.0, 1.0, 0.0],
        [0.5, 2.0, 1.0],
    ]
    actual = [0, 1]
    
    loss = compute_loss(predicted, actual)
    print("Loss:", loss)
    
