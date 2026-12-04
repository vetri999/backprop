"""VinciGPT learning mechanism: Part 1 — loss computation only.

Run transformer.py once to create transformer_output.npz, then run this file.
All mathematics is explicit NumPy; no automatic differentiation.
"""

import numpy as np
from transformer import load_snapshot


def compute_loss(logits, Y):
    """Input: logits (B,T,V), target IDs Y (B,T). Output: probabilities, token losses, mean loss."""
    if logits.ndim != 3 or Y.shape != logits.shape[:2]:
        raise ValueError("Expected logits (B,T,V) and targets (B,T).")
    if not np.isfinite(logits).all() or not np.issubdtype(Y.dtype, np.integer):
        raise ValueError("Logits must be finite and target IDs must be integers.")
    if np.any(Y < 0) or np.any(Y >= logits.shape[-1]):
        raise ValueError("Target ID outside vocabulary.")

    # STEP 1.1 — Softmax: logits -> probability of each vocabulary token.
    # Subtract the maximum logit for numerical stability.
    shifted_logits = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted_logits)
    exp_sum = np.sum(exp_logits, axis=-1, keepdims=True)
    probabilities = exp_logits / exp_sum

    # STEP 1.2 — Cross-entropy: probabilities + target IDs -> loss per position.
    # log(p) = shifted_logits - log(exp_sum); avoids log(0) on underflow.
    log_probabilities = shifted_logits - np.log(exp_sum)
    target_log_probabilities = np.take_along_axis(
        log_probabilities, Y[..., None], axis=-1
    ).squeeze(-1)
    token_losses = -target_log_probabilities

    # STEP 1.3 — Mean loss: individual token losses -> one scalar.
    loss = np.mean(token_losses)

    return {"probabilities": probabilities, "token_losses": token_losses, "loss": loss}


def main():
    # Restore the exact forward pass from transformer.py.
    output = load_snapshot()
    result = compute_loss(output["logits"], output["Y"])
    print("Probabilities shape:", result["probabilities"].shape)
    print("Target token IDs:\n", output["Y"])
    print("Loss per token:\n", result["token_losses"])
    print("Mean loss:", result["loss"])


if __name__ == "__main__":
    main()
