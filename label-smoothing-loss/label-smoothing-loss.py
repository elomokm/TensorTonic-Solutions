def label_smoothing_loss(predictions: list, target: int, epsilon: float) -> float:
    """
    Returns cross-entropy loss for the smoothed target distribution.
    """
    K = len(predictions)
    loss = 0.0
    for i, p in enumerate(predictions):
        # Étape 1 : cible lissée q_i
        q = epsilon / K              # part équitable pour chaque classe
        if i == target:
            q += 1 - epsilon         # la bonne classe récupère le reste
        # Étape 2 : cross-entropy
        loss -= q * math.log(p)
    return loss