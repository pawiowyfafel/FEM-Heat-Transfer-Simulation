import math
import re
import numpy as np
from numpy.polynomial.legendre import leggauss
import pandas as pd
import os
import csv

class Node:
    def __init__(self,id_, x, y):
        self.id_ = int(id_)
        self.x = float(x)
        self.y = float(y)

    def coords(self): return (self.x, self.y)

    def __repr__(self):
        return f"Node {self.id_}: ({self.x:.12f}, {self.y:.12f})"

class Element:
    def __init__(self,id_, ids):
        self.id_ = int(id_)
        self.nodes = [int(i) for i in ids]
        self.jakobiany = []
        self.H = np.zeros((4,4))
        self.Hbc = np.zeros((4,4))
        self.P = np.zeros(4)
        self.C = np.zeros((4,4))

    def __repr__(self):
        return f"Element {self.id_}: nodes {self.nodes}"

class GlobalData:
    def __init__(self):
        self.SimulationTime = 0
        self.SimulationStepTime = 0
        self.Conductivity = 0
        self.Alfa = 0
        self.Tot = 0
        self.InitialTemp = 0
        self.Density = 0
        self.SpecificHeat = 0
        self.nN = 0
        self.nE = 0

    def show(self):
        for k, v in vars(self).items():
            print(f"{k}: {v}")

class Grid:
    def __init__(self):
        self.global_data = GlobalData()
        self.nodes = {}
        self.elements = {}
        self.bc_nodes = []

    def get_node(self, id_):
        return self.nodes[int(id_)]

    def get_element(self, id_):
        return self.elements[int(id_)]

def read_file(filename):
    g = Grid()
    with open(filename, 'r') as f:
        lines = [ln.rstrip() for ln in f]

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        # ---- Globalne wartości (dodałem brakujące klucze) ----
        if line.startswith("SimulationTime"):
            g.global_data.SimulationTime = float(line.split()[1])
        elif line.startswith("SimulationStepTime"):
            g.global_data.SimulationStepTime = float(line.split()[1])
        elif line.startswith("Conductivity"):
            g.global_data.Conductivity = float(line.split()[1])
        elif line.startswith("Alfa"):
            g.global_data.Alfa = float(line.split()[1])
        elif line.startswith("Tot"):
            g.global_data.Tot = float(line.split()[1])
        elif line.startswith("InitialTemp"):
            g.global_data.InitialTemp = float(line.split()[1])
        elif line.startswith("Density"):
            g.global_data.Density = float(line.split()[1])
        elif line.startswith("SpecificHeat"):
            g.global_data.SpecificHeat = float(line.split()[1])
        elif line.startswith("Nodes number"):
            # "Nodes number 16" -> split()[2] == '16'
            g.global_data.nN = int(line.split()[2])
        elif line.startswith("Elements number"):
            g.global_data.nE = int(line.split()[2])

        # ---- Węzły ----
        elif line.startswith("*Node"):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("*Element"):
                parts = [p.strip() for p in lines[i].split(',') if p.strip() != '']
                if len(parts) >= 3:
                    nid, x, y = parts[:3]
                    node = Node(nid, x, y)
                    g.nodes[node.id_] = node
                i += 1
            continue

        # ---- Elementy ----
        elif line.startswith("*Element"):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("*BC") and not lines[i].strip().startswith("*"):
                parts = [p.strip() for p in lines[i].split(',') if p.strip() != '']
                if len(parts) >= 5:
                    eid = parts[0]
                    ids = parts[1:5]
                    elem = Element(eid, ids)
                    g.elements[elem.id_] = elem
                i += 1
            continue

        # ---- Warunki brzegowe ----
        elif line.startswith("*BC"):
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].strip().startswith("*"):
                ids = [int(p) for p in re.split(r'[,\s]+', lines[i].strip()) if p != '']
                g.bc_nodes.extend(ids)
                i += 1
            continue

        i += 1

    return g

def Element_uniwersalny_srodek(npc):
    nodes, weights = Gauss_wezly_wagi(npc) # pobranie wezłów i wag
    punkty_elementu_gaussa = []
    eta_1 = nodes # zapisanie xi i eta, czyli punktów gaussa z tabeli
    xi_1 = nodes

    for et in eta_1:
        for xi in xi_1:
            punkty_elementu_gaussa.append((xi, et)) # tworzenie punktówna elemencie od dołu od lewej do prawej

    dN_dxi = np.zeros((npc**2, 4))
    dN_deta = np.zeros((npc**2, 4))
    for idx, (xi, et) in enumerate(punkty_elementu_gaussa):
        dnxi, dneta = dN_dxi_eta(xi, et)
        dN_dxi[idx, :] = dnxi
        dN_deta[idx, :] = dneta
    # tworzenie tabelki elementu uniwersalnego, czyli policzenie pochodnej funkcji
    # kształtu po xi i eta, ilość wierszy zależy od ilości punktów gaussa, a kolumn zawsze 4 bo 4 funkcje kształtu
    return dN_dxi, dN_deta

def Element_uniwersalny_powierzchnia(N_P_C_P):
    nodes, weights = Gauss_wezly_wagi(N_P_C_P)

    prawa_sciana = []
    gorna_sciana = []
    dolna_sciana = []
    lewa_sciana = []

    for i in range(N_P_C_P):
        xi = nodes[i]
        eta = -1.0
        N = Funkcje_ksztaltu(xi, eta)
        dolna_sciana.append((weights[i], N))

    for i in range(N_P_C_P):
        xi = 1.0
        eta = nodes[i]
        N = Funkcje_ksztaltu(xi, eta)
        prawa_sciana.append((weights[i], N))

    for i in range(N_P_C_P):
        xi = nodes[i]
        eta = 1.0
        N = Funkcje_ksztaltu(xi, eta)
        gorna_sciana.append((weights[i], N))

    for i in range(N_P_C_P):
        xi = -1.0
        eta = nodes[i]
        N = Funkcje_ksztaltu(xi, eta)
        lewa_sciana.append((weights[i], N))

    return dolna_sciana, prawa_sciana, gorna_sciana, lewa_sciana

def Element_uniwersalny_C(npc):
    nodes, weights = Gauss_wezly_wagi(npc) # pobranie wezłów i wag

    N_w_punktach = np.zeros((npc**2, 4))

    idx = 0
    for eta in nodes:
        for xi in nodes:
            n1, n2, n3, n4 = Funkcje_ksztaltu(xi, eta)
            N_w_punktach[idx, 0] = n1
            N_w_punktach[idx, 1] = n2
            N_w_punktach[idx, 2] = n3
            N_w_punktach[idx, 3] = n4
            idx += 1
    return N_w_punktach


def Funkcje_ksztaltu(xi, eta):

    N1 = 0.25 * (1 - xi) * (1 - eta)
    N2 = 0.25 * (1 + xi) * (1 - eta)
    N3 = 0.25 * (1 + xi) * (1 + eta)
    N4 = 0.25 * (1 - xi) * (1 + eta)

    return N1, N2, N3, N4

def dN_dxi_eta(xi, eta):

    # liczenie pochodnych po prostu, prezentacja slajd 14

    dN_dxi = np.zeros(4)
    dN_deta = np.zeros(4)

    # dN/dxi
    dN_dxi[0] = -0.25 * (1 - eta)  # dN1/dxi
    dN_dxi[1] =  0.25 * (1 - eta)  # dN2/dxi
    dN_dxi[2] =  0.25 * (1 + eta)  # dN3/dxi
    dN_dxi[3] = -0.25 * (1 + eta)  # dN4/dxi

    # dN/deta
    dN_deta[0] = -0.25 * (1 - xi)  # dN1/deta
    dN_deta[1] = -0.25 * (1 + xi)  # dN2/deta
    dN_deta[2] =  0.25 * (1 + xi)  # dN3/deta
    dN_deta[3] =  0.25 * (1 - xi)  # dN4/deta

    return dN_dxi, dN_deta

def oblicz_jakobian(element, grid, dN_dxi, dN_deta, punkt_idx):

    J = np.zeros((2,2))
    dNdxi = dN_dxi[punkt_idx, :] # pobranie odpowiednio xi i eta
    dNdeta = dN_deta[punkt_idx, :]

    # pobranie kordynatów x i y poszczególnych węzłów w elemencie
    coords = np.array([grid.get_node(nid).coords() for nid in element.nodes])

    # obliczenie jakobiana, slajd 16, czyli iloczyn odpowiedniego wiersza elemntu uniwersalnego i odpowiednio x lub y danego węzła
    J[0,0] = np.sum(dNdxi * coords[:,0])
    J[0,1] = np.sum(dNdxi * coords[:,1])
    J[1,0] = np.sum(dNdeta * coords[:,0])
    J[1,1] = np.sum(dNdeta * coords[:,1])

    return J

# funkcja liczy wszystkie jakobiany dla danego elementu, czyli 4 dla 2 npc lub 9 dla 3 npc
def oblicz_jakobiany_dla_elementu(element, grid, npc, element_uniwersalny):
    dN_dxi, dN_deta = element_uniwersalny
    element.jakobiany = []
    for i in range(npc**2):
        J = oblicz_jakobian(element, grid, dN_dxi, dN_deta, i)
        element.jakobiany.append(J)

def liczenie_dN_dx_dy(element_uniwersalny, jakobian):

    # pobranie wyznacznika
    detJ = np.linalg.det(jakobian)
    # sprawdzenie czy jest poprawny
    if abs(detJ) < 1e-14:
        raise ValueError("Zła wartość jakobianu")
    # odwrocenie macierzy (ona juz zawiera ten wyznacznik)
    invJ = np.linalg.inv(jakobian)
    dN_dxi, dN_deta = element_uniwersalny
    dN_dxi_eta = np.array([dN_dxi, dN_deta])
    # mnozenie odwroconego jakobiana i i dN po dxi i deta, slajd 18
    dN_dx_dy = invJ @ dN_dxi_eta
    # rozdzielenie na x i y
    dN_dx = dN_dx_dy[0, :]
    dN_dy = dN_dx_dy[1, :]
    return dN_dx, dN_dy

def macierz_H_w_punkcie(dN_dx, dN_dy, k):

    # mnozenie odpowiednio dx i dy przez ich trasnponowane macierze
    dNdx_dNdxT = np.outer(dN_dx, dN_dx)
    dNdy_dNdyT = np.outer(dN_dy, dN_dy)
    # mnozenie orzez wspolczynnik k (conductivity)
    H_pc = k * (dNdx_dNdxT + dNdy_dNdyT)
    # zwrocenie H dla elementu, bez mnozenia przez wagi i det bo bedzie to robione podczas liczenia dla elementu
    return H_pc

def macierz_Hbc_dla_elementu(element, grid, alfa, element_uniwersalny_powierzchnia):

    dol, prawo, gora, lewo = element_uniwersalny_powierzchnia
    element_nodesID = element.nodes
    boki_index = [
        (0,1,dol),
        (1,2,prawo),
        (2,3, gora),
        (3,0,lewo)
    ]

    for bok_idx, (idx1, idx2, punkty_calkowania) in enumerate(boki_index):
        node1_idx = element_nodesID[idx1]
        node2_idx = element_nodesID[idx2]

        if (node1_idx in grid.bc_nodes) and (node2_idx in grid.bc_nodes):
            n1 = grid.get_node(node1_idx)
            n2 = grid.get_node(node2_idx)
            dlugosc_boku = math.sqrt((n2.x - n1.x)**2 + (n2.y - n1.y)**2)
            detJ_powierzchnia = dlugosc_boku / 2.0

            H_bc_bok = np.zeros((4,4))

            for waga, N in punkty_calkowania:
                N_Nt = np.outer(N, N)
                H_bc_bok += waga * alfa * N_Nt * detJ_powierzchnia

            element.Hbc += H_bc_bok

def wektor_P_dla_elementu(element, grid, alfa, t_amb, element_uniwersalny_powierzchnia):

    dol, prawo, gora, lewo = element_uniwersalny_powierzchnia
    element_nodesID = element.nodes
    boki_index = [
        (0,1,dol),
        (1,2,prawo),
        (2,3, gora),
        (3,0,lewo)
    ]

    for bok_idx, (idx1, idx2, punkty_calkowania) in enumerate(boki_index):
        node1_idx = element_nodesID[idx1]
        node2_idx = element_nodesID[idx2]

        if (node1_idx in grid.bc_nodes) and (node2_idx in grid.bc_nodes):
            n1 = grid.get_node(node1_idx)
            n2 = grid.get_node(node2_idx)
            dlugosc_boku = math.sqrt((n2.x - n1.x)**2 + (n2.y - n1.y)**2)
            detJ_powierzchnia = dlugosc_boku / 2.0

            P_bok = np.zeros(4)

            for waga, N in punkty_calkowania:
                N_1 = np.array(N)
                P_bok += waga * alfa * N_1 * detJ_powierzchnia * t_amb

            element.P += P_bok

def macierz_H_dla_elementu(element, grid, N_P_C, element_uniwersalny, k):

    dN_dxi, dN_deta = element_uniwersalny
    nodes, weights = Gauss_wezly_wagi(N_P_C)
    H_elem = np.zeros((4, 4))
    wagi_punktow = []
    # tablica odpowiednich wag dla punktow elementu do pozniejszego mnozenia
    for w_eta in weights:
        for w_xi in weights:
            wagi_punktow.append(w_xi * w_eta)

    idx = 0
    for eta in nodes:
        for xi in nodes:
            # pobranie odpowiedniego jakobianu dla punktu elementu
            J = element.jakobiany[idx]
            # wyznacznik
            detJ = np.linalg.det(J)
            # odwrocenie macierzy
            invJ = np.linalg.inv(J)
            # odpowiednie wiersze dla punktu
            dN_dxi_row = dN_dxi[idx, :]
            dN_deta_row = dN_deta[idx, :]
            # obliczenie dN_dx oraz dN_dy
            dN_dx, dN_dy = liczenie_dN_dx_dy((dN_dxi_row, dN_deta_row), J)
            # macierz H w punkcie
            H_pc = macierz_H_w_punkcie(dN_dx, dN_dy, k)
            # mnozenie przez wyznacznik oraz odpowiednie wagi dla punktu
            dV = detJ * wagi_punktow[idx]
            H_elem += H_pc * dV
            idx += 1

    # zapisanie macierzy H dla elementu
    element.H = H_elem.copy()
    return H_elem

def macierz_C_dla_elementu(element, grid, N_P_C, ELEM_UNIV_C, ro, cp):
    nodes, weights = Gauss_wezly_wagi(N_P_C)
    C_elem = np.zeros((4,4))

    wagi_punktow = []
    for w_eta in weights:
        for w_xi in weights:
            wagi_punktow.append(w_xi * w_eta)

    for i in range(N_P_C**2):
        detJ = np.linalg.det(element.jakobiany[i])
        N = ELEM_UNIV_C[i]
        N_NT = np.outer(N, N)
        C_elem += N_NT * ro * cp * detJ * wagi_punktow[i]

    element.C = C_elem


def agreguj_macierz_H(lista_elementow, grid):

    # liczba węzłów to liczba kluczy w słowniku
    n = len(grid.nodes)
    H_global = np.zeros((n, n))

    # iterujemy po wszystkich elementach
    for element in lista_elementow:
        H_local = element.H + element.Hbc
        node_ids = element.nodes  # np. [1, 2, 5, 4]

        # przechodzimy po lokalnych i globalnych indeksach
        for i_local, i_global in enumerate(node_ids):
            for j_local, j_global in enumerate(node_ids):
                # klucze są 1-based, więc zmniejszamy o 1, by indeksować od 0
                H_global[i_global - 1, j_global - 1] += H_local[i_local, j_local]

    return H_global

def agreguj_wektor_P(lista_elementow, grid):
    n = len(grid.nodes)
    P_global = np.zeros(n)

    for element in lista_elementow:
        P_local = element.P
        node_ids = element.nodes

        for i_local, i_global in enumerate(node_ids):
            P_global[i_global - 1] += P_local[i_local]

    return P_global

def agreguj_macierz_C(lista_elementow, grid):
    n = len(grid.nodes)
    C_global = np.zeros((n, n))

    for element in lista_elementow:
        C_local = element.C
        node_ids = element.nodes

        for i_local, i_global in enumerate(node_ids):
            for j_local, j_global in enumerate(node_ids):
                C_global[i_global - 1, j_global - 1] += C_local[i_local, j_local]

    return C_global

def solve_gauss_elimination(A, b):
    n = len(b)
    M = np.hstack([A, b.reshape(-1, 1)]).astype(float)

    for i in range(n):
        pivot_row = i + np.argmax(np.abs(M[i:, i]))
        if i != pivot_row:
            M[[i, pivot_row]] = M[[pivot_row, i]]

        if abs(M[i, i]) < 1e-12:
            raise ValueError("Macierz jest osobliwa (dzielenie przez zero).")

        for j in range(i + 1, n):
            factor = M[j, i] / M[i, i]
            M[j, i:] -= factor * M[i, i:]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        sum_ax = np.sum(M[i, i+1:n] * x[i+1:n])
        x[i] = (M[i, n] - sum_ax) / M[i, i]

    return x

def Gauss_wezly_wagi(n):

    wezly, wagi = leggauss(n)
    return wezly, wagi

def Gauss_1D(f, a, b, n):

    wezly, wagi = Gauss_wezly_wagi(n)
    fx = f(wezly)
    return np.dot(wagi, fx)

def Gauss_2D(f, ax, bx, ay, by, nx, ny):

    nx_wezly, nx_wagi = Gauss_wezly_wagi(nx)
    ny_wezly, ny_wagi = Gauss_wezly_wagi(ny)
    X, Y = np.meshgrid(nx_wezly, ny_wezly, indexing='ij')
    W = np.outer(nx_wagi, ny_wagi)
    F = f(X, Y)
    return np.sum(W * F)

# Zmienna globalna, liczba punktów całkowania w elemencie po objętości
N_P_C_O = 2
# Zmienna globalna, liczba punktów całkowania na powierzchni elementu po powierzchni
N_P_C_P = 2
# Zmienna globalna, element uniwersalny liczony tylko raz bo się nie zmienia
ELEM_UNIV = Element_uniwersalny_srodek(N_P_C_O)
# Zmienna globalna, element uniwersalny powierzchni bc
DOL, PRAWO, GORA, LEWO = Element_uniwersalny_powierzchnia(N_P_C_P)
ELEM_UNIV_POWIRZCHNIA = (DOL, PRAWO, GORA, LEWO)
ELEM_UNIV_C = Element_uniwersalny_C(N_P_C_O)

if __name__ == "__main__":
    filename = "Test_2_4_4.txt"
    grid = read_file(filename)

    # grid.get_node( id węzła od 1 a nie od zera ) ->
    # zwraca dwie współrzędne

    # grid.get_node( id węzła od 1 a nie od zera ).coords ->
    # zwraca dwie współrzędne

    # grid.get_node( id węzła od 1 a nie od zera ).x (lub .y) ->
    # zwraca odpowiednio wartość x lub y danego węzła

    # grid.get_element( id elementu ) -> nic nie zwraca wtedy jest błąd

    # grid.get_element (id elementu ).nodes ->
    # zwraca listę węzłów, które wchodzą w skład danego elementu, można wybrać kontkretny wybierając go z listy ....nodes[id węzłą]

    # grid.bc_nodes[ id elementu listy warunków brzegowych ] -> zwraca element listy BC

    # grid.global_data.{ nazwa potrzebnego parametru } -> zwraca wartość danego parametru
    # grid.global_data.show() -> drukuje wszystkie key i values

    #     for key, value in vars(gd).items():
    #         print(value)                      -> iteruje i wypisuje wszystkie wartosci parametrów


    # print(grid.get_node(7).coords())  # (x,y)
    # print(grid.get_element(2).nodes)  # [2,3,7,6]
    # print("BC nodes:", grid.bc_nodes[0])
    # print(grid.get_node(1).coords())
    # print(grid.get_element(1).nodes[0])
    # print(grid.global_data.SimulationTime)
    # gd = grid.global_data
    # for key, value in vars(gd).items():
    #     print(value)
    # print(f"Alfa = {grid.global_data.Alfa} ")
    # grid.global_data.show()
    # losowa_operacja = grid.get_node(1).x + grid.get_node(1).y
    # print(losowa_operacja)
    #
    # def f1(x):
    #     return (5 * x * x) + (3 * x) + 6
    #
    # def f2(x, y):
    #     return (5 * x * x * y * y) + (3 * x * y) + 6
    #
    # print(Gauss_1D(f1, -1, 1, 2))
    # print(Gauss_1D(f1, -1, 1, 3))
    # print(Gauss_2D(f2, -1, 1, -1, 1, 2, 2))
    # print(Gauss_2D(f2, -1, 1, -1, 1, 3, 3))
    # print(Gauss_wezly_wagi(N_P_C))
    # dndxi, dndeta = Element_uniwersalny(N_P_C)
    # print(dndxi)
    # print(dndeta)
    # e = grid.get_element(1)
    # print(e.jakobiany[0])
    # tworzenie wszystkich jakobianow dla kazdego punktu
    # e = grid.get_element(1) - element do zmiennej e
    # print(e.jakobiany[0]) - mozna wyciagnac z niego odpowiedni jakobian dla danego wezla albo macierz H
    # print(e.H)
    # petla wypisujaca wszystkie H
    # for elem in grid.elements.values():
    #     print(f"Element {elem.id_}:")
    #     print(f"Macierz H :\n {elem.H}")

    # k = grid.global_data.Conductivity
    # ro = grid.global_data.Density
    # cp = grid.global_data.SpecificHeat
    #
    # for elem in grid.elements.values():
    #     oblicz_jakobiany_dla_elementu(elem, grid, N_P_C_O, ELEM_UNIV)
    #     macierz_H_dla_elementu(elem, grid, N_P_C_O, ELEM_UNIV, k)
    #
    # for elem in grid.elements.values():
    #     macierz_Hbc_dla_elementu(elem, grid, grid.global_data.Alfa, ELEM_UNIV_POWIRZCHNIA)
    #
    # for elem in grid.elements.values():
    #     wektor_P_dla_elementu(elem, grid, grid.global_data.Alfa, grid.global_data.Tot, ELEM_UNIV_POWIRZCHNIA)
    #
    # for elem in grid.elements.values():
    #     macierz_C_dla_elementu(elem, grid, N_P_C_O, ELEM_UNIV_C, ro, cp)
    #
    # for elem in grid.elements.values():
    #     print(f"Element {elem.id_}:")
    #     for i, J in enumerate(elem.jakobiany):
    #         detJ = np.linalg.det(J)
    #         inv = np.linalg.inv(J)
    #         invdetJ = np.linalg.det(inv)
    #         print(f"  Punkt Gaussa {i + 1}:")
    #         print(J)
    #         print(f"    det(J) = {detJ:.6f}")
    #         print(f"    1/det(J) = {invdetJ:.6f}")
    #     print(f"Macierz H :\n {elem.H}")
    #
    # H_global = agreguj_macierz_H(list(grid.elements.values()), grid)
    # P_global = agreguj_wektor_P(list(grid.elements.values()), grid)
    # C_global = agreguj_macierz_C(list(grid.elements.values()), grid)
    # node_ids = list(grid.nodes.keys())
    # df_H = pd.DataFrame(H_global, index=node_ids, columns=node_ids)
    # print(df_H.round(4))
    # np.savetxt("C_global.csv", C_global, fmt="%.6f", delimiter=";")
    # print(LEWO)
    # for elem in grid.elements.values():
    #     print(f"Element {elem.id_}:\n")
    #     print(f"Wektor C: {elem.C}")
    #
    # for i in range(16):
    #     print(f"pole {i} = {P_global[i]}")
    #
    # print("\n--- Rozwiązywanie układu równań [H]{t} = {P} ---")
    # try:
    #
    #     temperatury = solve_gauss_elimination(H_global, P_global)
    #     print("Obliczone temperatury w węzłach:")
    #     for i, t in enumerate(temperatury):
    #         print(f"Węzeł {node_ids[i]}: {t:.4f}")
    #
    # except Exception as e:
    #     print(f"Błąd podczas rozwiązywania: {e}")

    csv_filename = os.path.splitext(filename)[0] + ".csv"
    k = grid.global_data.Conductivity
    ro = grid.global_data.Density
    cp = grid.global_data.SpecificHeat
    dt = grid.global_data.SimulationStepTime
    t_sim = grid.global_data.SimulationTime
    t_init = grid.global_data.InitialTemp
    t_amb = grid.global_data.Tot
    alfa = grid.global_data.Alfa

    n_nodes = len(grid.nodes)
    node_ids = list(grid.nodes.keys())

    for elem in grid.elements.values():
        oblicz_jakobiany_dla_elementu(elem, grid, N_P_C_O, ELEM_UNIV)
        macierz_H_dla_elementu(elem, grid, N_P_C_O, ELEM_UNIV, k)
        macierz_C_dla_elementu(elem, grid, N_P_C_O, ELEM_UNIV_C, ro, cp)
        macierz_Hbc_dla_elementu(elem, grid, alfa, ELEM_UNIV_POWIRZCHNIA)
        wektor_P_dla_elementu(elem, grid, alfa, t_amb, ELEM_UNIV_POWIRZCHNIA)

    T_prev = np.full(n_nodes, t_init)
    current_time = 0.0
    step_count = 0

    with open(csv_filename, mode='w', newline='') as csv_file:
        writer = csv.writer(csv_file)

        header = ["Time [s]", "T_min [K]", "T_max [K]"] + [f"Node_{nid}" for nid in node_ids]
        writer.writerow(header)

        while current_time < t_sim:
            step_count += 1
            H_global_eff = np.zeros((n_nodes, n_nodes))
            P_global_eff = np.zeros(n_nodes)

            for elem in grid.elements.values():
                node_ids_elem = elem.nodes
                H_local_sum = elem.H + elem.Hbc
                C_dt = elem.C / dt
                H_eff_local = H_local_sum + C_dt
                T_k_elem = np.array([T_prev[nid - 1] for nid in node_ids_elem])
                P_eff_local = elem.P + np.dot(C_dt, T_k_elem)

                for i_local, i_global in enumerate(node_ids_elem):
                    P_global_eff[i_global - 1] += P_eff_local[i_local]
                    for j_local, j_global in enumerate(node_ids_elem):
                        H_global_eff[i_global - 1, j_global - 1] += H_eff_local[i_local, j_local]

            try:
                T_next = solve_gauss_elimination(H_global_eff, P_global_eff)
            except ValueError as e:
                print(f"Błąd w kroku {step_count}: {e}")
                break

            current_time += dt
            T_prev = T_next.copy()

            min_temp = np.min(T_next)
            max_temp = np.max(T_next)

            print(f"t = {current_time:.2f} [s]: T_min = {min_temp:.4f}, T_max = {max_temp:.4f}")

            row = [round(current_time, 2), round(min_temp, 4), round(max_temp, 4)] + [round(t, 4) for t in T_next]
            writer.writerow(row)

    print("\n--- SYMULACJA ZAKOŃCZONA ---")
    print(f"Ostateczne temperatury (t = {current_time:.2f} s):")
    for i, t in enumerate(T_prev):
        print(f"Węzeł {node_ids[i]}: {t:.4f} [K]")