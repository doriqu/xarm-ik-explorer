"""
DOFBOT 5-DOF -- IK analytique, version "geometrique direct -> servo" (sans repere DH).

Chaine :  (X, Y, Z, phi)  ->  angles geometriques theta'_i  ->  commandes servo.
Le modele DH (fk) ne sert QU'A VALIDER la solution (controle independant).

Conventions (plan vertical du bras, R vers la droite, Z vers le haut)
  theta'1 : azimut de la cible, arctan2(Y, X)                          (servo1 = theta'1)
  theta'2 : direction de L3 / horizontale, ANTIHORAIRE                  (servo2 = theta'2)
  theta'3 : deflexion de L4 / prolongement de L3, ANTIHORAIRE           (servo3 = 90 + theta'3)
  theta'4 : deflexion de L56 / prolongement de L4, ANTIHORAIRE          (servo4 = 90 + theta'4)
  phi     : inclinaison de l'outil / horizontale, ANTIHORAIRE
  Fermeture : phi = theta'2 + theta'3 + theta'4
  Coude haut : J3 au-dessus de la corde J2-J4  <=>  theta'3 < 0
  Coude bas  : J3 en dessous de la corde       <=>  theta'3 > 0
"""
import numpy as np

# ─────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────
L1, L2, L3, L4, L5, L6 = 66.05, 41.45, 82.85, 82.85, 73.85, 90.0
L56 = L5 + L6

OFFSET = np.array([np.pi/2, np.pi/2, np.pi/2, 0, np.pi/2])   # servo -> angles DH (FK uniquement)

JOINT_LIMITS_SERVO = [
    (0, 180),
    (0, 180),
    (0, 180),
    (0, 180),
    (0, 270),
]

# ─────────────────────────────────────────────────────────────
# FK (modele DH) -- utilisee pour valider les solutions IK
# ─────────────────────────────────────────────────────────────
def fk(angles_servos_deg):
    t = np.radians(angles_servos_deg) - OFFSET
    T1, T2, T3, T4, T5 = t
    c, s = np.cos, np.sin
    T01 = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,L1],[0,0,0,1]], dtype=float)
    T12 = np.array([[-s(T1),0,c(T1),0],[c(T1),0,s(T1),0],[0,1,0,L2],[0,0,0,1]], dtype=float)
    T23 = np.array([[-s(T2),-c(T2),0,-L3*s(T2)],[c(T2),-s(T2),0,L3*c(T2)],[0,0,1,0],[0,0,0,1]], dtype=float)
    T34 = np.array([[c(T3),-s(T3),0,L4*c(T3)],[s(T3),c(T3),0,L4*s(T3)],[0,0,1,0],[0,0,0,1]], dtype=float)
    T45 = np.array([[c(T4),0,s(T4),0],[s(T4),0,-c(T4),0],[0,1,0,0],[0,0,0,1]], dtype=float)
    T56 = np.array([[c(T5),-s(T5),0,0],[s(T5),c(T5),0,0],[0,0,1,L56],[0,0,0,1]], dtype=float)
    T06 = T01 @ T12 @ T23 @ T34 @ T45 @ T56
    return T06[:3, 3], T06

def fk_geometrique(servos_deg):
    """Modele direct plan (R, Z) en angles geometriques -- meme resultat que fk()."""
    s1, s2, s3, s4, _ = servos_deg
    t1, t2, t3, t4 = np.radians([s1, s2, s3 - 90, s4 - 90])
    d3 = t2                  # direction de L3
    d4 = t2 + t3             # direction de L4
    d5 = t2 + t3 + t4        # direction de L56  (= phi)
    R = L3*np.cos(d3) + L4*np.cos(d4) + L56*np.cos(d5)
    Z = L1 + L2 + L3*np.sin(d3) + L4*np.sin(d4) + L56*np.sin(d5)
    return np.array([R*np.cos(t1), R*np.sin(t1), Z])

# ─────────────────────────────────────────────────────────────
# IK : geometrique -> servo
# ─────────────────────────────────────────────────────────────
def ik(X, Y, Z, phi_deg=0, theta5_servo_deg=90, coude_haut=False, verbose=True):
    """
    coude_haut=True  : J3 au-dessus de la corde J2-J4  (theta'3 < 0)
    coude_haut=False : J3 en dessous de la corde       (theta'3 > 0)   [defaut historique]
    """
    phi = np.radians(phi_deg)

    th1 = np.degrees(np.arctan2(Y, X))                         # 1. azimut

    R_cible = np.hypot(X, Y)                                   # 2. pivot du poignet
    R_m4 = R_cible - L56*np.cos(phi)
    Z_m4 = Z - L56*np.sin(phi) - L1 - L2
    dist = np.hypot(R_m4, Z_m4)
    if dist > L3 + L4 + 0.5:
        if verbose: print("  Hors workspace dist={:.2f}".format(dist))
        return None
    if dist < abs(L3 - L4):
        if verbose: print("  Trop proche dist={:.2f}".format(dist))
        return None

    cos3 = np.clip((R_m4**2 + Z_m4**2 - L3**2 - L4**2) / (2*L3*L4), -1.0, 1.0)   # 3. Al-Kashi
    sin3 = (-1 if coude_haut else 1) * np.sqrt(1 - cos3**2)
    th3 = np.arctan2(sin3, cos3)                               # theta'3 (antihoraire)

    A = L3 + L4*np.cos(th3)                                    # 4. epaule
    B = L4*np.sin(th3)
    th2 = np.arctan2(Z_m4, R_m4) - np.arctan2(B, A)            # theta'2 = alpha - beta

    th4 = phi - th2 - th3                                      # 5. fermeture  phi = th2 + th3 + th4

    servos = np.array([th1,                                    # 6. conversion directe
                       np.degrees(th2),
                       90.0 + np.degrees(th3),
                       90.0 + np.degrees(th4),
                       theta5_servo_deg])

    for i, (v, (lo, hi)) in enumerate(zip(servos, JOINT_LIMITS_SERVO)):
        if not (lo <= v <= hi):
            if verbose: print("  SERVO FAIL J{}={:.2f} [{},{}]".format(i+1, v, lo, hi))
            return None

    err = np.linalg.norm(np.array([X, Y, Z]) - fk(servos)[0])  # validation FK
    if err > 1.0:
        if verbose: print("  FK FAIL err={:.2f}mm".format(err))
        return None
    return np.round(servos, 2)

# ─────────────────────────────────────────────────────────────
# Repli sur phi
# ─────────────────────────────────────────────────────────────
def ik_auto(X, Y, Z, phi_deg=0, theta5_servo_deg=90, step=5):
    for coude in [False, True]:
        r = ik(X, Y, Z, phi_deg, theta5_servo_deg, coude, verbose=False)
        if r is not None:
            return r, phi_deg
    for delta in range(step, 181, step):
        for phi_try in [phi_deg + delta, phi_deg - delta]:
            for coude in [False, True]:
                r = ik(X, Y, Z, phi_try, theta5_servo_deg, coude, verbose=False)
                if r is not None:
                    return r, phi_try
    return None, None

# ─────────────────────────────────────────────────────────────
# Miroir : cibles Y < 0
# ─────────────────────────────────────────────────────────────
def ik_miroir(X, Y, Z, phi_deg=0, theta5_servo_deg=90, verbose=False):
    """
    1. resoudre la cible opposee (-X,-Y,Z)  (azimut dans [0,180])
    2. J1 = arctan2(-Y,-X)                  (plan vertical de la cible opposee)
    3. reflexion du bras / axe vertical :  s_i -> 180 - s_i  pour i = 2,3,4
    4. validation FK sur la VRAIE cible
    """
    r_opp, phi_u = ik_auto(-X, -Y, Z, phi_deg, theta5_servo_deg)
    if r_opp is None:
        if verbose: print("  Miroir: ik_auto sur (-X,-Y,Z) echouee")
        return None, None
    servos = np.array([np.degrees(np.arctan2(-Y, -X)),
                       180.0 - r_opp[1], 180.0 - r_opp[2], 180.0 - r_opp[3],
                       theta5_servo_deg])
    for i, (v, (lo, hi)) in enumerate(zip(servos, JOINT_LIMITS_SERVO)):
        if not (lo <= v <= hi):
            if verbose: print("  Miroir SERVO FAIL J{}={:.2f} [{},{}]".format(i+1, v, lo, hi))
            return None, None
    err = np.linalg.norm(np.array([X, Y, Z]) - fk(servos)[0])
    if err > 1.0:
        if verbose: print("  Miroir FK FAIL err={:.2f}mm".format(err))
        return None, None
    return np.round(servos, 2), phi_u

def ik_auto_full(X, Y, Z, phi_deg=0, theta5_servo_deg=90, step=5):
    r, pu = ik_auto(X, Y, Z, phi_deg, theta5_servo_deg, step)      # 1. direct (tous les phi)
    if r is not None:
        return r, pu
    return ik_miroir(X, Y, Z, phi_deg, theta5_servo_deg)           # 2. miroir (avec ses propres phi)

# ─────────────────────────────────────────────────────────────
# MANIPULABILITE
# ─────────────────────────────────────────────────────────────
def manipulabilite(angles_servos_deg):
    t = np.radians(angles_servos_deg) - OFFSET
    T1, T2, T3, T4, T5 = t
    c, s = np.cos, np.sin
    T01 = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,L1],[0,0,0,1]], dtype=float)
    T12 = np.array([[-s(T1),0,c(T1),0],[c(T1),0,s(T1),0],[0,1,0,L2],[0,0,0,1]], dtype=float)
    T23 = np.array([[-s(T2),-c(T2),0,-L3*s(T2)],[c(T2),-s(T2),0,L3*c(T2)],[0,0,1,0],[0,0,0,1]], dtype=float)
    T34 = np.array([[c(T3),-s(T3),0,L4*c(T3)],[s(T3),c(T3),0,L4*s(T3)],[0,0,1,0],[0,0,0,1]], dtype=float)
    T45 = np.array([[c(T4),0,s(T4),0],[s(T4),0,-c(T4),0],[0,1,0,0],[0,0,0,1]], dtype=float)
    T56 = np.array([[c(T5),-s(T5),0,0],[s(T5),c(T5),0,0],[0,0,1,L56],[0,0,0,1]], dtype=float)
    T02=T01@T12;T03=T02@T23;T04=T03@T34;T05=T04@T45;T06=T05@T56
    pe = T06[:3, 3]
    J = np.zeros((3, 5))
    for i, T in enumerate([T01, T02, T03, T04, T05]):
        z = T[:3, 2]; p = T[:3, 3]
        J[:, i] = np.cross(z, pe - p)
    return np.sqrt(abs(np.linalg.det(J @ J.T)))

# ─────────────────────────────────────────────────────────────
# VALIDATION
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    SEP = "=" * 68
    CASES = [
        # (X, Y, Z, phi_in, label)
        (0,      163.85, 273.20,  0, "HOME"),
        (0,      164,    273,     0, "HOME + bruit"),
        (0,      0,      437.05, 90, "Vertical"),
        (-163.85,0,      273.20,  0, "X negatif"),
        (100,    150,    300,     0, "Cas general"),
        (100,    150,    300,    10, "Cas general phi=10"),
        (150,    100,    300,     0, "Cas general 2"),
        (100,    0,      350,    45, "Axe X"),
        (0,      200,    250,    20, "Limite"),
        (80,     80,     350,    30, "Cas general 3"),
        (0,     -163.85, 273.20,  0, "Miroir HOME"),
        (0,     -150,    280,    15, "Miroir axe Y"),
        (100,   -100,    300,     0, "Miroir X+Y-"),
        (-100,  -100,    300,     0, "Miroir X-Y-"),
        (50,    -120,    300,    10, "Miroir general"),
        (0,     -200,    250,    20, "Miroir limite"),
    ]
    print(SEP); ok = 0
    for X, Y, Z, p, label in CASES:
        r, pu = ik_auto_full(X, Y, Z, phi_deg=p)
        if r is None:
            print("  FAIL {:<22} aucune solution".format(label)); continue
        err = np.linalg.norm(np.array([X, Y, Z]) - fk(r)[0])
        ok += err < 1.0
        print("  {} {:<22} phi_in={:4} phi_out={:4}  servos={}  err={:.3f} mm"
              .format("OK  " if err < 1.0 else "ERR ", label, p, pu, r, err))
    print(SEP); print("  Reussis : {}/{}".format(ok, len(CASES))); print(SEP)
