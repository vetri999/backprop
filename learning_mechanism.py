from math import log

def compute_loss(prediction, actual):

    #step1 - exponentiate the prediction values to get only positive values
    e = 2.718281828459045
    exponentiated_prediction = []
    for position in prediction:
        scores = []
        for logits in position:
            scores.append(e ** logits)
        exponentiated_prediction.append(scores)
    print("Exponentiated Prediction:", exponentiated_prediction)


    #step2 - get predicted Probability from probability distribution of each position
    probability_distribution = []
    for position_scores in exponentiated_prediction:
        total = sum(position_scores)

        position_probabilities = []
        for score in position_scores:
            position_probabilities.append(score/total)

        probability_distribution.append(position_probabilities)  
    
    predicted_probabilities = []
    for t in range (len(actual)):
        predicted_probabilities.append(probability_distribution[t][actual[t]])
    print("Predicted Probabilities:", predicted_probabilities)


    #step3 - compute total probability of the sequence

    log_probabilities = []
    for p in predicted_probabilities:
        log_probabilities.append(log(p))
    print("Log Probabilities:", log_probabilities)
    loss = sum(log_probabilities) / len(log_probabilities)
    return loss

def computational_paths():
    # This function can be used to demonstrate the computational paths of the loss calculation
    pass


if __name__ == "__main__":

    # Input 1
    prediction = [
        [2.0, 1.0, 0.0],
        [0.5, 2.0, 1.0],
    ]
    
    actual = [0, 1] # Input 2
    
    loss = compute_loss(prediction, actual)
    computational_paths()
    print("Loss:", loss)
    
