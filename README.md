# ==============================================================
# calcul_racine_et_systeme.py
# --------------------------------------------------------------
# Programme Python : 
#   - Recherche de la racine de f(x) = x² - 2
#     à l’aide de plusieurs méthodes numériques :
#       • Dichotomie
#       • Balayage
#       • Sécante
#       • Newton-Raphson
#   - Résolution d’un système d’équations linéaires
#     par la méthode du pivot de Gauss
# Auteur :Jiagho 
# ==============================================================

from scipy.optimize import bisect, root_scalar

# ==============================================================
# 1️⃣  Fonctions de calcul de racine
# ==============================================================

# Définition de la fonction
def f(x):
    return x**2 - 2

# Définition de la dérivée de f
def f_prime(x):
    return 2 * x

# --------------------------------------------------------------
# Méthode de la Dichotomie
# --------------------------------------------------------------
def dichotomie(a, b, seuil):
    x, y, s = a, b, a
    if f(y) == 0:
        s = y
    while (y - x) >= seuil and f(x) * f(y) < 0:
        s = (x + y) / 2
        if f(x) * f(s) < 0:
            y = s
        else:
            x = s
    return s

# --------------------------------------------------------------
# Méthode du Balayage
# --------------------------------------------------------------
def balayage(a, b, seuil):
    x = a
    while (f(x) * f(x + seuil)) > 0 and (x + seuil) <= b:
        x += seuil
    return x + (seuil / 2)

# --------------------------------------------------------------
# Méthode de la Sécante
# --------------------------------------------------------------
def secante(a, b, seuil):
    x0, x1 = a, b
    s = x0
    if f(x1) == 0:
        s = x1
    while f(x0) * f(x1) < 0 and abs(x0 - x1) >= seuil:
        s = (x0 * f(x1) - x1 * f(x0)) / (f(x1) - f(x0))
        if f(s) * f(x1) > 0:
            x1 = s
        else:
            x0 = s
    return s

# --------------------------------------------------------------
# Méthode de Newton-Raphson
# --------------------------------------------------------------
def methode_newton(a, seuil):
    x0 = a
    s = x0
    if f_prime(x0) != 0:
        s = x0 - (f(x0) / f_prime(x0))
    while f_prime(s) != 0 and abs(s - x0) >= seuil:
        x0 = s
        s = x0 - (f(x0) / f_prime(x0))
    return s


# ==============================================================
# 2️⃣  Méthode du Pivot de Gauss pour un système linéaire
# ==============================================================
def pivot_gauss():
    """
    Résout le système :
        x + y = 1
        x - y = 1
        3x + y = 3
    """
    mat = [
        [1, 1, 1],
        [1, -1, 1],
        [3, 1, 3]
    ]

    # Élimination de x
    for i in range(1, 3):
        coeff = mat[i][0] / mat[0][0]
        for j in range(3):
            mat[i][j] -= coeff * mat[0][j]

    # Élimination de y
    coeff = mat[2][1] / mat[1][1]
    for j in range(3):
        mat[2][j] -= coeff * mat[1][j]

    # Remontée
    y = mat[1][2] / mat[1][1]
    x = (mat[0][2] - mat[0][1] * y) / mat[0][0]

    print("\n=== Méthode du Pivot de Gauss ===")
    print(f"Les solutions du système sont : x = {x}, y = {y}")


# ==============================================================
# 3️⃣  Programme principal
# ==============================================================
if __name__ == "__main__":
    print("=== Calcul des racines de f(x) = x² - 2 ===\n")

    # Calcul des racines avec les méthodes manuelles
    racine_dicho = dichotomie(1, 2, 0.01)
    racine_balay = balayage(1, 2, 0.01)
    racine_sec = secante(1, 2, 0.01)
    racine_newt = methode_newton(1, 0.01)

    # Calcul avec les fonctions prédéfinies de SciPy
    racine_dicho_predef = bisect(f, 1, 2)
    racine_sec_predef = root_scalar(f, method='secant', x0=1, x1=2)
    racine_newt_predef = root_scalar(f, x0=1, fprime=f_prime, method='newton')

    # Affichage des résultats
    print(f"Racine (dichotomie)           = {racine_dicho}")
    print(f"Racine (dichotomie prédéfinie) = {racine_dicho_predef}\n")

    print(f"Racine (balayage)              = {racine_balay}\n")

    print(f"Racine (sécante)               = {racine_sec}")
    print(f"Racine (sécante prédéfinie)    = {racine_sec_predef.root}\n")

    print(f"Racine (Newton)                = {racine_newt}")
    print(f"Racine (Newton prédéfinie)     = {racine_newt_predef.root}\n")

    # Résolution du système d’équations linéaires
    pivot_gauss()

