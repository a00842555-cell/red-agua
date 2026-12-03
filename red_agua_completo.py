import math
import random

from collections import deque, defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# - Punto 1
def _id(tok):
    try:
        return int(tok)
    except ValueError:
        return tok


def read_network(path):
    """Lee el archivo y regresa un dict con nodos, aristas, oficina y nuevos."""
    header, sections, current = [], {}, None
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("["):
                current = line.split("]")[0].strip("[ ").upper()
                sections[current] = []
                continue
            toks = line.replace(",", " ").replace(";", " ").split()
            if current is None:
                header = toks
            else:
                sections[current].append(toks)

    # el nombre de algunas secciones varía entre instancias
    alias = {"OFFICES": "OFFICE", "NEW NODES": "NEW", "NEW NODE": "NEW",
             "NEW OFFICES": "NEW OFFICE", "NODE": "NODES", "EDGE": "EDGES"}
    sections = {alias.get(k, k): v for k, v in sections.items()}

    if "NODES" not in sections or "EDGES" not in sections:
        raise ValueError(
            f"'{path}' no parece una instancia: faltan las secciones [NODES] y "
            f"[EDGES]. ¿Pasaste un archivo de salida en lugar del original?")

    nodes = {}
    for t in sections.get("NODES", []):
        nid = _id(t[0])
        nodes[nid] = {
            "x": float(t[1]),
            "y": float(t[2]),
            "source": t[3].lower() in ("1", "true", "t", "yes", "si"),
        }

    edges = []
    for t in sections.get("EDGES", []):
        edges.append({"u": _id(t[0]), "v": _id(t[1]), "cap": float(t[2])})

    office = _id(sections["OFFICE"][0][0]) if sections.get("OFFICE") else None
    new_nodes = [
        {"x": float(t[0]), "y": float(t[1]), "diam": float(t[2])}
        for t in sections.get("NEW", [])
    ]
    new_office = (
        _id(sections["NEW OFFICE"][0][0]) if sections.get("NEW OFFICE") else None
    )

    # validación contra el encabezado (número de nodos y aristas)
    if len(header) >= 2 and header[0].isdigit() and header[1].isdigit():
        if int(header[0]) != len(nodes) or int(header[1]) != len(edges):
            print(f"[AVISO] El encabezado dice {header[0]} nodos y {header[1]} "
                  f"aristas, pero se leyeron {len(nodes)} y {len(edges)}.")
    return {"nodes": nodes, "edges": edges, "office": office,
            "new": new_nodes, "new_office": new_office}


# Punto 2
def add_lengths(net):

    nodes = net["nodes"]
    for e in net["edges"]:
        a, b = nodes[e["u"]], nodes[e["v"]]
        e["len"] = math.sqrt((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2)
    return net["edges"]


# Punto 3
def sectorize(net):

    #Bellman-Ford multi-fuente:

    nodes, edges = net["nodes"], net["edges"]
    INF = float("inf")
    EPS = 1e-9
    dist = {n: INF for n in nodes}
    sector = {n: None for n in nodes}
    parent = {n: None for n in nodes}
    for n, d in nodes.items():
        if d["source"]:
            dist[n], sector[n] = 0.0, n

    for _ in range(len(nodes) - 1):
        cambio = False
        for e in edges:
            for a, b in ((e["u"], e["v"]), (e["v"], e["u"])):
                if sector[a] is None:
                    continue
                nd = dist[a] + e["len"]
                mejor = nd < dist[b] - EPS
                empate = (abs(nd - dist[b]) <= EPS and not nodes[b]["source"]
                          and _orden(sector[a]) < _orden(sector[b]))
                if mejor or empate:
                    dist[b], sector[b], parent[b] = nd, sector[a], a
                    cambio = True
        if not cambio:
            break

    sectors = {}
    for n, s in sector.items():
        if s is not None:
            sectors.setdefault(s, []).append(n)

    closed, open_, unreachable = [], [], []
    for i, e in enumerate(edges):
        su, sv = sector[e["u"]], sector[e["v"]]
        if su is None or sv is None:
            unreachable.append(i)
        elif su != sv:
            closed.append(i)
        else:
            open_.append(i)
    return {"dist": dist, "sector": sector, "parent": parent,
            "sectors": sectors, "closed": closed, "open": open_,
            "unreachable": unreachable,
            "orphans": [n for n, s in sector.items() if s is None]}


 # -----Punto 4
def farthest_nodes_by_sector(net, res):
    """Por cada sector, obtiene la fuente, el nodo más lejano y su distancia."""
    srcs = sorted(res["sectors"], key=_orden)
    farthest = []
    for i, s in enumerate(srcs, 1):
        members = res["sectors"][s]
        farthest_node = max(
            members,
            key=lambda n: (res["dist"][n], -_orden(n)[0], str(n)),
        )
        farthest.append({
            "sector_num": i,
            "source": s,
            "target": farthest_node,
            "distance": res["dist"][farthest_node],
        })
    return farthest

# ---- Punto 5
def _bfs_augmenting_path(adj, cap, flow, src, snk, parent):
    """Busca un camino con capacidad residual positiva de src a snk."""
    eps = 1e-9
    visited = {src}
    parent.clear()
    queue = deque([src])

    while queue:
        u = queue.popleft()
        if u == snk:
            return True
        for v in adj[u]:
            residual = cap[u][v] - flow[u][v]
            if v not in visited and residual > eps:
                visited.add(v)
                parent[v] = u
                queue.append(v)
    return False


def max_flow_by_sector(net, res, farthest):
    """Calcula el flujo máximo y el uso de cada tubería en cada sector."""
    edges = net["edges"]
    flow_results = []

    for item in farthest:
        s = item["source"]
        src = item["source"]
        snk = item["target"]

        adj = defaultdict(list)
        cap = defaultdict(lambda: defaultdict(float))
        sector_edges = []

        for idx, e in enumerate(edges):
            u, v, c = e["u"], e["v"], e["cap"]
            if res["sector"][u] == s and res["sector"][v] == s:
                if v not in adj[u]:
                    adj[u].append(v)
                if u not in adj[v]:
                    adj[v].append(u)
                cap[u][v] += c
                cap[v][u] += c
                sector_edges.append((idx, e))

        flow = defaultdict(lambda: defaultdict(float))
        parent = {}
        max_flow = 0.0

        if src != snk and snk in adj:
            while _bfs_augmenting_path(adj, cap, flow, src, snk, parent):
                bottleneck = float("inf")
                curr = snk
                while curr != src:
                    p = parent[curr]
                    bottleneck = min(bottleneck, cap[p][curr] - flow[p][curr])
                    curr = p

                curr = snk
                while curr != src:
                    p = parent[curr]
                    flow[p][curr] += bottleneck
                    flow[curr][p] -= bottleneck
                    curr = p

                max_flow += bottleneck

        usage = []
        for idx, e in sector_edges:
            u, v, c = e["u"], e["v"], e["cap"]
            used = abs(flow[u][v])          # flujo neto por la tubería (flow[v][u] = -flow[u][v])
            if used < 1e-9:
                used = 0.0
            usage.append({
                "edge_idx": idx,
                "u": u,
                "v": v,
                "used": min(used, c),
                "cap": c,
            })

        flow_results.append({
            "sector_num": item["sector_num"],
            "source": src,
            "target": snk,
            "max_flow": max_flow,
            "edges": usage,
        })

    return flow_results


# ---------------------------------------------------------------------
# Punto 6: Ruta de muestreo
# ---------------------------------------------------------------------
def all_pairs_shortest(net):
    """Floyd-Warshall sobre TODAS las tuberías (las calles siguen a las
    tuberías, así que las cerradas por sectorización también se caminan).
    Regresa ids, índice de cada id, matriz de distancias y matriz 'nxt'
    para reconstruir el camino real nodo por nodo."""
    ids = sorted(net["nodes"], key=_orden)
    idx = {n: i for i, n in enumerate(ids)}
    n = len(ids)
    INF = float("inf")
    D = [[INF] * n for _ in range(n)]
    nxt = [[None] * n for _ in range(n)]
    for i in range(n):
        D[i][i] = 0.0
        nxt[i][i] = i
    for e in net["edges"]:
        a, b, w = idx[e["u"]], idx[e["v"]], e["len"]
        if w < D[a][b]:                 # si hay tuberías paralelas, la más corta
            D[a][b] = D[b][a] = w
            nxt[a][b], nxt[b][a] = b, a
    for k in range(n):
        Dk = D[k]
        for i in range(n):
            Di, dik = D[i], D[i][k]
            if dik == INF:
                continue
            for j in range(n):
                nd = dik + Dk[j]
                if nd < Di[j] - 1e-9:
                    Di[j] = nd
                    nxt[i][j] = nxt[i][k]
    return {"ids": ids, "idx": idx, "D": D, "nxt": nxt}


def _real_path(ap, a, b):
    """Camino real (lista de ids) de a a b usando la matriz nxt."""
    i, j = ap["idx"][a], ap["idx"][b]
    if ap["nxt"][i][j] is None:
        raise ValueError(f"No hay camino entre {a} y {b}")
    path = [i]
    while i != j:
        i = ap["nxt"][i][j]
        path.append(i)
    return [ap["ids"][k] for k in path]


def _tour_cost(t, D):
    return sum(D[t[k]][t[(k + 1) % len(t)]] for k in range(len(t)))


def _nearest_neighbor(start, targets, D):
    t, pending = [start], set(targets) - {start}
    while pending:
        last = t[-1]
        nxt = min(pending, key=lambda j: (D[last][j], j))
        t.append(nxt)
        pending.remove(nxt)
    return t


def _two_opt(t, D):
    """Invierte tramos mientras eso acorte el recorrido (la oficina, t[0], no se mueve)."""
    n, mejoro = len(t), True
    while mejoro:
        mejoro = False
        for i in range(1, n - 1):
            a, b = t[i - 1], t[i]
            for j in range(i + 1, n):
                c, d = t[j], t[(j + 1) % n]
                delta = D[a][c] + D[b][d] - D[a][b] - D[c][d]
                if delta < -1e-9:
                    t[i:j + 1] = reversed(t[i:j + 1])
                    a, b = t[i - 1], t[i]
                    mejoro = True
    return t


def _or_opt(t, D):
    """Mueve tramos de 1 a 3 nodos a otra posición (normal o invertidos)."""
    n, mejoro_algo = len(t), False
    mejoro = True
    while mejoro:
        mejoro = False
        for k in (1, 2, 3):
            for i in range(1, n - k + 1):
                seg = t[i:i + k]
                p, q = t[i - 1], t[(i + k) % n]
                quitar = D[p][seg[0]] + D[seg[-1]][q] - D[p][q]
                resto = t[:i] + t[i + k:]
                mejor = (-1e-9, None, None)
                for pos in range(len(resto)):
                    x, y = resto[pos], resto[(pos + 1) % len(resto)]
                    for s in (seg, seg[::-1]):
                        delta = D[x][s[0]] + D[s[-1]][y] - D[x][y] - quitar
                        if delta < mejor[0]:
                            mejor = (delta, pos, s)
                if mejor[1] is not None:
                    pos, s = mejor[1], mejor[2]
                    t[:] = resto[:pos + 1] + list(s) + resto[pos + 1:]
                    mejoro = mejoro_algo = True
                    break
            if mejoro:
                break
    return t, mejoro_algo


def _local_search(t, D):
    while True:
        _two_opt(t, D)
        _, cambio = _or_opt(t, D)
        if not cambio:
            return t


def _double_bridge(t, rng):
    """Perturbación: corta el recorrido en 4 tramos y los reacomoda."""
    n = len(t)
    if n < 8:
        return t[:]
    a, b, c = sorted(rng.sample(range(2, n - 1), 3))
    return t[:a] + t[b:c] + t[a:b] + t[c:]


def solve_route(start, targets, D, iters=300, seed=7):
    """TSP sobre la red: vecino más cercano + 2-opt + Or-opt, y después
    búsqueda local iterada (perturba y vuelve a mejorar, se queda con la mejor)."""
    t = _local_search(_nearest_neighbor(start, targets, D), D)
    best, best_cost = t[:], _tour_cost(t, D)
    rng = random.Random(seed)
    cur, cur_cost = best[:], best_cost
    for _ in range(iters):
        cand = _local_search(_double_bridge(cur, rng), D)
        c = _tour_cost(cand, D)
        if c < cur_cost - 1e-9:
            cur, cur_cost = cand, c
            if c < best_cost - 1e-9:
                best, best_cost = cand[:], c
    return best, best_cost


def sampling_route(net, ap, office, nodes_to_visit=None, iters=300):
    """Ruta cerrada desde 'office' que pasa por todos los nodos pedidos.
    El orden se calcula sobre distancias de camino más corto y luego cada
    salto se expande a su camino real, así solo se camina entre vecinos."""
    idx, ids, D = ap["idx"], ap["ids"], ap["D"]
    if nodes_to_visit is None:
        nodes_to_visit = list(net["nodes"])
    targets = [idx[n] for n in nodes_to_visit] + [idx[office]]
    order_i, _ = solve_route(idx[office], targets, D, iters=iters)
    order = [ids[i] for i in order_i]

    walk = [office]
    for a, b in zip(order, order[1:] + [office]):
        walk += _real_path(ap, a, b)[1:]

    elen = {}
    for e in net["edges"]:
        k = frozenset((e["u"], e["v"]))
        elen[k] = min(elen.get(k, float("inf")), e["len"])
    steps, acc, seen = [], 0.0, {office}
    for a, b in zip(walk, walk[1:]):
        L = elen[frozenset((a, b))]          # falla si a y b no son vecinos
        acc += L
        sample = b not in seen
        seen.add(b)
        steps.append({"from": a, "to": b, "len": L, "acc": acc, "sample": sample})
    return {"office": office, "order": order, "walk": walk, "steps": steps,
            "total": acc, "visited": len(seen), "required": len(set(targets))}


# ---------------------------------------------------------------------
# Punto 7: Expansión de la red y nueva oficina
# ---------------------------------------------------------------------
def expand_network(net):
    """Cada nodo nuevo se conecta al nodo NO-fuente más cercano (distancia
    euclidiana) entre los que ya existen en ese momento; se agregan en el
    orden del archivo. El id nuevo es el mayor id + 1."""
    # copia independiente de la red (los valores son números/booleanos, así que
    # basta copiar cada diccionario; no se modifica la red original)
    net2 = {
        "nodes": {n: dict(d) for n, d in net["nodes"].items()},
        "edges": [dict(e) for e in net["edges"]],
        "office": net["office"],
        "new": [dict(nn) for nn in net["new"]],
        "new_office": net["new_office"],
    }
    nodes = net2["nodes"]
    new_edges = []
    for nn in net2["new"]:
        nid = max(n for n in nodes if isinstance(n, int)) + 1
        best = min((n for n, d in nodes.items() if not d["source"]),
                   key=lambda n: ((nodes[n]["x"] - nn["x"]) ** 2 +
                                  (nodes[n]["y"] - nn["y"]) ** 2, _orden(n)))
        nodes[nid] = {"x": nn["x"], "y": nn["y"], "source": False, "new": True}
        e = {"u": nid, "v": best, "cap": nn["diam"]}
        net2["edges"].append(e)
        new_edges.append(e)
    add_lengths(net2)
    return net2, new_edges


def two_office_plan(net, ap, o1, o2, iters=300):
    """Cada nodo se asigna a la oficina más cercana por la red (empate: la
    oficina original) y cada ingeniero hace su propio recorrido cerrado."""
    D, idx = ap["D"], ap["idx"]
    grupos = {o1: [], o2: []}
    for n in net["nodes"]:
        d1, d2 = D[idx[o1]][idx[n]], D[idx[o2]][idx[n]]
        grupos[o1 if d1 <= d2 + 1e-9 else o2].append(n)
    rutas = {o: sampling_route(net, ap, o, grupos[o], iters=iters) for o in (o1, o2)}
    largos = [rutas[o]["total"] for o in (o1, o2)]
    return {"o1": o1, "o2": o2, "groups": grupos, "routes": rutas,
            "max": max(largos), "total": sum(largos)}


def best_new_office(net, ap, office, proposed, top=8):
    """Prueba TODOS los nodos como segunda oficina.
    Criterio: minimizar el recorrido más largo de los dos ingenieros (ambos
    deben terminar en el día y la carga queda balanceada); desempate por la
    distancia total. Primero un filtro rápido (sin búsqueda iterada) y luego
    se refinan los mejores candidatos y el propuesto."""
    rapido = []
    for c in net["nodes"]:
        if c == office:
            continue
        p = two_office_plan(net, ap, office, c, iters=0)
        rapido.append((p["max"], p["total"], c))
    rapido.sort(key=lambda r: (r[0], r[1], _orden(r[2])))
    finalistas = [c for _, _, c in rapido[:top]]
    if proposed not in finalistas:
        finalistas.append(proposed)
    planes = {c: two_office_plan(net, ap, office, c) for c in finalistas}
    ranking = sorted(planes.values(),
                     key=lambda p: (round(p["max"], 6), round(p["total"], 6), _orden(p["o2"])))
    return {"proposed": planes[proposed], "best": ranking[0],
            "ranking": ranking, "screen": rapido}


# ---------------------------------------------------------------------
# Punto 8: Salidas en texto
# ---------------------------------------------------------------------
def _orden(x):
    """Ordena ids numéricamente (1, 2, 10) y los de texto al final."""
    return (0, x, "") if isinstance(x, int) else (1, 0, str(x))


def format_output(net, res, title, farthest=None, flow_results=None):
    """Salida completa en un solo texto: puntos 2 y 3 siempre; 4 y 5 si se pasan."""
    nodes, edges = net["nodes"], net["edges"]
    L = []
    L.append("\n")
    L.append("=" * 70)
    L.append(f"RED DE DISTRIBUCIÓN DE AGUA - {title}")
    L.append("=" * 70)
    L.append(f"Nodos: {len(nodes)}   Aristas: {len(edges)}   "
             f"Fuentes: {sum(1 for n in nodes.values() if n['source'])}   "
             f"Oficina: {net['office']}")

    # ---------------- Punto 2
    L.append("\n--- PUNTO 2: Longitud de las tuberías ---")
    L.append(f"{'Nodo A':>8} {'Nodo B':>8} {'Capacidad':>10} {'Longitud':>12}")
    for e in edges:
        L.append(f"{str(e['u']):>8} {str(e['v']):>8} {e['cap']:>10.2f} {e['len']:>12.4f}")
    L.append(f"Longitud total de tubería: {sum(e['len'] for e in edges):.4f}")

    # ---------------- Punto 3
    L.append("\n--- PUNTO 3: Sectorización ---")
    srcs = sorted(res["sectors"], key=_orden)
    L.append("\nResumen por sector")
    L.append(f"{'Sector':>7} {'Fuente':>7} {'Nodos':>6}")
    for i, s in enumerate(srcs, 1):
        L.append(f"{i:>7} {str(s):>7} {len(res['sectors'][s]):>6}")

    L.append("\nNodos de cada sector")
    for i, s in enumerate(srcs, 1):
        members = sorted(res["sectors"][s], key=_orden)
        L.append(f"  Sector {i} (fuente {s}):")
        for k in range(0, len(members), 10):          # 10 nodos por renglón
            L.append("    " + " ".join(f"{str(m):>4}" for m in members[k:k + 10]))
    if res["orphans"]:
        L.append("\nNodos sin conexión a ninguna fuente: "
                 + ", ".join(map(str, sorted(res["orphans"], key=_orden))))

    L.append(f"\nTuberías cerradas ({len(res['closed'])})")
    if res["closed"]:
        num = {s: i for i, s in enumerate(srcs, 1)}
        closed = sorted(res["closed"],
                        key=lambda i: (_orden(edges[i]["u"]), _orden(edges[i]["v"])))
        L.append(f"{'Arista':>10} {'Sectores':>10} {'Capacidad':>10} {'Longitud':>10}")
        for i in closed:
            e = edges[i]
            par = f"{num[res['sector'][e['u']]]}-{num[res['sector'][e['v']]]}"
            L.append(f"{str(e['u']) + '-' + str(e['v']):>10} {par:>10} "
                     f"{e['cap']:>10.1f} {e['len']:>10.2f}")
    else:
        L.append("  (ninguna)")

    # ---------------- Punto 4
    if farthest is not None:
        L.append("\n--- PUNTO 4: Frescura del agua (nodo más lejano por sector) ---")
        L.append(f"{'Sector':>7} {'Fuente':>8} {'Más lejano':>12} {'Distancia':>12}")
        for item in farthest:
            L.append(f"{item['sector_num']:>7} {str(item['source']):>8} "
                     f"{str(item['target']):>12} {item['distance']:>12.4f}")

    # ---------------- Punto 5
    if flow_results is not None:
        L.append("\n--- PUNTO 5: Flujo máximo por sector ---")
        for r in flow_results:
            L.append(f"\nSector {r['sector_num']} | Origen: {r['source']} -> "
                     f"Destino: {r['target']} | Flujo máximo: {r['max_flow']:.2f}")
            if not r["edges"]:
                L.append("  Tuberías del sector: (ninguna)")
                continue
            L.append(f"  {'Tubería':>12} {'Uso / Capacidad':>22}")
            for e in r["edges"]:
                par = f"{e['u']}-{e['v']}"
                uso_txt = f"{e['used']:.2f} de {e['cap']:.2f}"
                L.append(f"  {par:>12} {uso_txt:>22}")

    return "\n".join(L)


def format_route(r, titulo):
    L = [f"\n--- {titulo} ---",
         f"Oficina (inicio y fin): {r['office']}   Nodos a muestrear: {r['required']}   "
         f"Nodos visitados: {r['visited']}",
         f"{'Paso':>5} {'Desde':>7} {'Hacia':>7} {'Longitud':>12} {'Acumulado':>12}  Muestra"]
    for k, s in enumerate(r["steps"], 1):
        L.append(f"{k:>5} {str(s['from']):>7} {str(s['to']):>7} {s['len']:>12.4f} "
                 f"{s['acc']:>12.4f}  {'sí' if s['sample'] else '(solo paso)'}")
    L.append(f"DISTANCIA TOTAL DEL RECORRIDO: {r['total']:.4f}")
    L.append("Secuencia completa: " + " -> ".join(map(str, r["walk"])))
    return "\n".join(L)


def format_expansion(net, net2, new_edges, before, after, ruta_antes, ruta_despues, ofi):
    L = ["\n--- PUNTO 7: Expansión de la red ---",
         "Regla: cada nodo nuevo se enlaza al nodo existente más cercano (euclidiano) "
         "que no sea fuente.",
         f"{'Nodo nuevo':>11} {'x':>12} {'y':>12} {'Conectado a':>12} "
         f"{'Capacidad':>10} {'Longitud':>12}"]
    for e in new_edges:
        d = net2["nodes"][e["u"]]
        L.append(f"{str(e['u']):>11} {d['x']:>12.2f} {d['y']:>12.2f} {str(e['v']):>12} "
                 f"{e['cap']:>10.2f} {e['len']:>12.4f}")

    L.append("\nCambios en el estado de la red (antes -> después)")
    L.append(f"  Nodos: {len(net['nodes'])} -> {len(net2['nodes'])}   "
             f"Aristas: {len(net['edges'])} -> {len(net2['edges'])}")
    fa_b = {f["source"]: f for f in before["farthest"]}
    fl_b = {f["source"]: f for f in before["flow"]}
    fl_a = {f["source"]: f for f in after["flow"]}
    L.append(f"  {'Fuente':>7} {'Nodos':>10} {'Más lejano':>14} {'Distancia':>24} {'Flujo máx.':>18}")
    for f in after["farthest"]:
        s = f["source"]
        nb, na = len(before["res"]["sectors"].get(s, [])), len(after["res"]["sectors"][s])
        L.append(f"  {str(s):>7} {f'{nb} -> {na}':>10} "
                 f"{str(fa_b[s]['target']) + ' -> ' + str(f['target']):>14} "
                 f"{fa_b[s]['distance']:>11.2f} -> {f['distance']:<10.2f} "
                 f"{fl_b[s]['max_flow']:>7.2f} -> {fl_a[s]['max_flow']:<7.2f}")
    L.append(f"  Tuberías cerradas: {len(before['res']['closed'])} -> {len(after['res']['closed'])}")
    L.append(f"  Recorrido de muestreo (una oficina, {ruta_antes['office']}): "
             f"{ruta_antes['total']:.4f} -> {ruta_despues['total']:.4f}")

    # ---- Nueva oficina
    prop, best = ofi["proposed"], ofi["best"]
    L.append("\n--- PUNTO 7: Nueva oficina (un segundo ingeniero con su propio recorrido) ---")
    L.append("Reparto: cada nodo lo muestrea la oficina más cercana por la red.")
    L.append("Criterio para elegir la oficina: minimizar el recorrido MÁS LARGO de los dos "
             "ingenieros\n(los dos deben terminar en el día y la carga queda balanceada); "
             "desempate: menor distancia total.")
    L.append(f"\nCon una sola oficina ({ruta_despues['office']}) el recorrido es de "
             f"{ruta_despues['total']:.4f}.")
    for nombre, p in (("PROPUESTA", prop), ("MEJOR ENCONTRADA", best)):
        r1, r2 = p["routes"][p["o1"]], p["routes"][p["o2"]]
        L.append(f"\nOficina nueva {nombre}: nodo {p['o2']}")
        L.append(f"  Ingeniero oficina {p['o1']}: {len(p['groups'][p['o1']]):>3} nodos, "
                 f"recorrido {r1['total']:.4f}")
        L.append(f"  Ingeniero oficina {p['o2']}: {len(p['groups'][p['o2']]):>3} nodos, "
                 f"recorrido {r2['total']:.4f}")
        L.append(f"  Recorrido más largo: {p['max']:.4f}   Total: {p['total']:.4f}   "
                 f"(el día más largo baja {100 * (1 - p['max'] / ruta_despues['total']):.1f}% "
                 f"contra una sola oficina)")
    if best["o2"] == prop["o2"]:
        L.append(f"\nConclusión: el nodo propuesto ({prop['o2']}) ES el mejor lugar bajo este criterio.")
    else:
        L.append(f"\nConclusión: es mejor abrir la oficina en el nodo {best['o2']} que en el "
                 f"propuesto ({prop['o2']}): el recorrido más largo baja de {prop['max']:.4f} "
                 f"a {best['max']:.4f} ({100 * (1 - best['max'] / prop['max']):.1f}% menos).")
    L.append("\nMejores candidatos (refinados):")
    L.append(f"  {'Nodo':>6} {'Más largo':>12} {'Total':>12}")
    for p in ofi["ranking"]:
        marca = "  <- propuesto" if p["o2"] == prop["o2"] else ""
        L.append(f"  {str(p['o2']):>6} {p['max']:>12.4f} {p['total']:>12.4f}{marca}")

    for nombre, p in (("propuesta", prop), ("mejor", best)):
        if nombre == "mejor" and best["o2"] == prop["o2"]:
            continue
        for o in (p["o1"], p["o2"]):
            L.append(format_route(p["routes"][o],
                                  f"PUNTO 7: Recorrido del ingeniero en la oficina {o} "
                                  f"(oficina nueva {nombre}: {p['o2']})"))
    return "\n".join(L)


# ---------------------------------------------------------------------
# Punto 8: Gráficas
# ---------------------------------------------------------------------
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
          "tab:brown", "tab:pink", "tab:olive", "tab:cyan", "tab:gray"]


def plot_network(net, res, path, title):
    """a) nodos, conexiones, longitudes y capacidades."""
    nodes, edges = net["nodes"], net["edges"]
    fig, ax = plt.subplots(figsize=(11, 9))
    for e in edges:
        a, b = nodes[e["u"]], nodes[e["v"]]
        ax.plot([a["x"], b["x"]], [a["y"], b["y"]], "-", color="gray", lw=1)
        ax.text((a["x"] + b["x"]) / 2, (a["y"] + b["y"]) / 2,
                f"L={e['len']:.1f}\nC={e['cap']:g}", fontsize=6, ha="center",
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.5))
    for n, d in nodes.items():
        ax.scatter(d["x"], d["y"], s=160 if d["source"] else 60,
                   marker="s" if d["source"] else "o",
                   c="gold" if d["source"] else "lightblue", ec="k", zorder=3)
        ax.annotate(str(n), (d["x"], d["y"]), fontsize=7, ha="center",
                    va="center", zorder=4)
    ax.set_title(f"{title} - Red: longitudes (L) y capacidades (C)")
    ax.set_aspect("equal")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sectors(net, res, path, title):
    """b) fuentes y nodos del mismo sector; tuberías cerradas punteadas."""
    nodes, edges = net["nodes"], net["edges"]
    srcs = sorted(res["sectors"], key=str)
    color = {s: COLORS[i % len(COLORS)] for i, s in enumerate(srcs)}
    fig, ax = plt.subplots(figsize=(11, 9))
    for i, e in enumerate(edges):
        a, b = nodes[e["u"]], nodes[e["v"]]
        if i in res["closed"]:
            ax.plot([a["x"], b["x"]], [a["y"], b["y"]], "r--", lw=1.5)
        else:
            s = res["sector"][e["u"]]
            ax.plot([a["x"], b["x"]], [a["y"], b["y"]], "-",
                    color=color.get(s, "lightgray"), lw=1.5)
    for n, d in nodes.items():
        s = res["sector"][n]
        ax.scatter(d["x"], d["y"], s=220 if d["source"] else 70,
                   marker="*" if d["source"] else "o",
                   c=color.get(s, "white"), ec="k", zorder=3)
        ax.annotate(str(n), (d["x"], d["y"]), fontsize=7, xytext=(4, 4),
                    textcoords="offset points")
    handles = [plt.Line2D([], [], marker="o", ls="", color=color[s],
                          label=f"Sector fuente {s}") for s in srcs]
    handles.append(plt.Line2D([], [], color="r", ls="--", label="Tubería cerrada"))
    ax.legend(handles=handles, fontsize=8)
    ax.set_title(f"{title} - Sectorización")
    ax.set_aspect("equal")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _sector_colors(res):
    srcs = sorted(res["sectors"], key=_orden)
    return {s: COLORS[i % len(COLORS)] for i, s in enumerate(srcs)}, srcs


def _base(ax, net, color="lightgray", lw=1.0):
    nodes = net["nodes"]
    for e in net["edges"]:
        a, b = nodes[e["u"]], nodes[e["v"]]
        ax.plot([a["x"], b["x"]], [a["y"], b["y"]], "-", color=color, lw=lw, zorder=1)


def plot_sectors_farthest(net, res, farthest, path, title):
    """b) fuentes, nodo más lejano de cada sector y nodos del mismo sector."""
    nodes, edges = net["nodes"], net["edges"]
    color, srcs = _sector_colors(res)
    lejanos = {f["target"]: f for f in farthest}
    fig, ax = plt.subplots(figsize=(12, 10))
    closed = set(res["closed"])
    for i, e in enumerate(edges):
        a, b = nodes[e["u"]], nodes[e["v"]]
        if i in closed:
            ax.plot([a["x"], b["x"]], [a["y"], b["y"]], "--", color="red", lw=1.8, zorder=1)
        else:
            ax.plot([a["x"], b["x"]], [a["y"], b["y"]], "-",
                    color=color.get(res["sector"][e["u"]], "lightgray"), lw=1.8, zorder=1)
    for n, d in nodes.items():
        c = color.get(res["sector"][n], "white")
        if d["source"]:
            ax.scatter(d["x"], d["y"], s=380, marker="*", c=c, ec="k", lw=1.2, zorder=4)
        elif n in lejanos:
            ax.scatter(d["x"], d["y"], s=230, marker="D", c=c, ec="k", lw=2, zorder=4)
            ax.annotate(f"más lejano\nd={lejanos[n]['distance']:.1f}", (d["x"], d["y"]),
                        xytext=(10, -22), textcoords="offset points", fontsize=8,
                        fontweight="bold", zorder=5,
                        bbox=dict(fc="white", ec=c, alpha=0.9))
        else:
            ax.scatter(d["x"], d["y"], s=70, c=c, ec="k", zorder=3)
        ax.annotate(str(n), (d["x"], d["y"]), fontsize=7, xytext=(4, 4),
                    textcoords="offset points", zorder=5)
    h = [plt.Line2D([], [], marker="o", ls="", color=color[s], mec="k",
                    label=f"Sector fuente {s}") for s in srcs]
    h += [plt.Line2D([], [], marker="*", ls="", color="w", mec="k", ms=15, label="Fuente"),
          plt.Line2D([], [], marker="D", ls="", color="w", mec="k", ms=9, label="Nodo más lejano"),
          plt.Line2D([], [], color="red", ls="--", label="Tubería cerrada")]
    ax.legend(handles=h, fontsize=8, loc="best")
    ax.set_title(f"{title} - Sectores, fuentes y nodos más lejanos")
    ax.set_aspect("equal")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _draw_route(ax, net, r, color, label_len=True):
    nodes = net["nodes"]
    usados = {}
    for k, s in enumerate(r["steps"], 1):
        key = frozenset((s["from"], s["to"]))
        usados.setdefault(key, []).append(k)
    for k, s in enumerate(r["steps"], 1):
        a, b = nodes[s["from"]], nodes[s["to"]]
        key = frozenset((s["from"], s["to"]))
        rep = usados[key].index(k)
        # si la arista se recorre 2 veces, la segunda flecha se dibuja curva
        ax.annotate("", xy=(b["x"], b["y"]), xytext=(a["x"], a["y"]), zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8,
                                    shrinkA=6, shrinkB=6, mutation_scale=12,
                                    connectionstyle=f"arc3,rad={0.18 * rep}"))
        if label_len and rep == 0:
            pasos = ",".join(map(str, usados[key]))
            ax.text((a["x"] + b["x"]) / 2, (a["y"] + b["y"]) / 2,
                    f"#{pasos}\n{s['len']:.0f}", fontsize=5.5, ha="center", va="center",
                    zorder=3, bbox=dict(fc="white", ec=color, lw=0.5, alpha=0.85, pad=0.4))


def plot_route(net, r, path, title):
    """c) recorrido del punto 6: pasos numerados, longitud de cada arista y total."""
    nodes = net["nodes"]
    grande = len(nodes) > 50                    # PES: figura más grande para que se lea
    fig, ax = plt.subplots(figsize=(20, 15) if grande else (13, 11))
    _base(ax, net)
    _draw_route(ax, net, r, "tab:blue")
    for n, d in nodes.items():
        if n == r["office"]:
            ax.scatter(d["x"], d["y"], s=420, marker="P", c="red", ec="k", zorder=4)
        else:
            ax.scatter(d["x"], d["y"], s=180 if d["source"] else 55,
                       marker="*" if d["source"] else "o",
                       c="gold" if d["source"] else "lightblue", ec="k", zorder=4)
        ax.annotate(str(n), (d["x"], d["y"]), fontsize=7, xytext=(4, 4),
                    textcoords="offset points", zorder=5)
    h = [plt.Line2D([], [], marker="P", ls="", color="red", mec="k", ms=13, label="Oficina"),
         plt.Line2D([], [], color="tab:blue", label="Recorrido (#paso / longitud)")]
    ax.legend(handles=h, fontsize=9, loc="best")
    ax.set_title(f"{title} - Recorrido de muestreo desde la oficina {r['office']}\n"
                 f"{len(r['steps'])} tramos   |   Distancia total = {r['total']:.2f}")
    ax.set_aspect("equal")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_expanded(net2, res2, new_edges, path, title):
    """e) red actualizada: nodos nuevos, sus tuberías y la nueva sectorización."""
    nodes = net2["nodes"]
    color, srcs = _sector_colors(res2)
    nuevas = {id(e) for e in new_edges}
    closed = set(res2["closed"])
    fig, ax = plt.subplots(figsize=(12, 10))
    for i, e in enumerate(net2["edges"]):
        a, b = nodes[e["u"]], nodes[e["v"]]
        if id(e) in nuevas:
            ax.plot([a["x"], b["x"]], [a["y"], b["y"]], "-", color="black", lw=3.2, zorder=2)
            ax.annotate(f"Nodo {e['u']} -> {e['v']}\nL={e['len']:.1f}  C={e['cap']:g}",
                        ((a["x"] + b["x"]) / 2, (a["y"] + b["y"]) / 2),
                        xytext=(28, -34), textcoords="offset points", fontsize=8,
                        fontweight="bold", zorder=6,
                        arrowprops=dict(arrowstyle="-", color="black", lw=0.8),
                        bbox=dict(fc="lightyellow", ec="black", alpha=0.95))
        elif i in closed:
            ax.plot([a["x"], b["x"]], [a["y"], b["y"]], "--", color="red", lw=1.5, zorder=1)
        else:
            ax.plot([a["x"], b["x"]], [a["y"], b["y"]], "-",
                    color=color.get(res2["sector"][e["u"]], "lightgray"), lw=1.5, zorder=1)
    for n, d in nodes.items():
        c = color.get(res2["sector"][n], "white")
        if d.get("new"):
            ax.scatter(d["x"], d["y"], s=260, marker="h", c=c, ec="black", lw=1.5, zorder=4)
        else:
            ax.scatter(d["x"], d["y"], s=300 if d["source"] else 60,
                       marker="*" if d["source"] else "o", c=c, ec="k", zorder=3)
        ax.annotate(str(n), (d["x"], d["y"]), fontsize=7 if not d.get("new") else 9,
                    fontweight="bold" if d.get("new") else "normal",
                    xytext=(5, 5), textcoords="offset points", zorder=5)
    h = [plt.Line2D([], [], marker="o", ls="", color=color[s], mec="k",
                    label=f"Sector fuente {s}") for s in srcs]
    h += [plt.Line2D([], [], marker="h", ls="", color="w", mec="k", mew=2, ms=13, label="Nodo nuevo"),
          plt.Line2D([], [], color="black", lw=3, label="Tubería nueva"),
          plt.Line2D([], [], color="red", ls="--", label="Tubería cerrada")]
    ax.legend(handles=h, fontsize=8, loc="best")
    ax.set_title(f"{title} - Red actualizada con nodos nuevos")
    ax.set_aspect("equal")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_two_offices(net2, plan, path, title):
    """Recorridos de los dos ingenieros (oficina original y oficina nueva)."""
    nodes = net2["nodes"]
    cols = {plan["o1"]: "tab:blue", plan["o2"]: "tab:orange"}
    fig, ax = plt.subplots(figsize=(13, 11))
    _base(ax, net2)
    for o in (plan["o1"], plan["o2"]):
        _draw_route(ax, net2, plan["routes"][o], cols[o], label_len=False)
    duenio = {n: o for o, g in plan["groups"].items() for n in g}
    for n, d in nodes.items():
        if n in cols:
            ax.scatter(d["x"], d["y"], s=420, marker="P", c=cols[n], ec="k", lw=1.5, zorder=5)
        else:
            ax.scatter(d["x"], d["y"], s=60, c=cols[duenio[n]], ec="k", alpha=0.6, zorder=4)
        ax.annotate(str(n), (d["x"], d["y"]), fontsize=7, xytext=(4, 4),
                    textcoords="offset points", zorder=6)
    r1, r2 = plan["routes"][plan["o1"]], plan["routes"][plan["o2"]]
    h = [plt.Line2D([], [], color=cols[plan["o1"]], marker="P", ms=11, mec="k",
                    label=f"Oficina {plan['o1']}: {r1['total']:.1f}"),
         plt.Line2D([], [], color=cols[plan["o2"]], marker="P", ms=11, mec="k",
                    label=f"Oficina nueva {plan['o2']}: {r2['total']:.1f}")]
    ax.legend(handles=h, fontsize=9, loc="best")
    ax.set_title(f"{title}\nMás largo = {plan['max']:.2f}   |   Total = {plan['total']:.2f}")
    ax.set_aspect("equal")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------
# Programa completo (puntos 1 a 8) para una instancia
# ---------------------------------------------------------------------
def _analizar(net):
    add_lengths(net)
    res = sectorize(net)
    farthest = farthest_nodes_by_sector(net, res)
    flow = max_flow_by_sector(net, res, farthest)
    ap = all_pairs_shortest(net)
    ruta = sampling_route(net, ap, net["office"])
    return {"res": res, "farthest": farthest, "flow": flow, "ap": ap, "ruta": ruta}


# -main
def main(path):
    name = path.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0]

    # ----------------- ANTES de agregar los nodos nuevos
    net = read_network(path)
    A = _analizar(net)
    text_a = format_output(net, A["res"], f"{name} (ANTES de agregar nodos nuevos)",
                           A["farthest"], A["flow"])
    text_a += "\n" + format_route(A["ruta"], "PUNTO 6: Recorrido para muestreo de calidad")
    print(text_a)
    with open(f"{name}_antes.txt", "w", encoding="utf-8") as f:
        f.write(text_a)
    plot_network(net, A["res"], f"{name}_antes_a_red.png", f"{name} (antes)")
    plot_sectors_farthest(net, A["res"], A["farthest"],
                          f"{name}_antes_b_sectores.png", f"{name} (antes)")
    plot_route(net, A["ruta"], f"{name}_antes_c_recorrido.png", f"{name} (antes)")

    # ----------------- DESPUÉS de agregar los nodos nuevos
    net2, new_edges = expand_network(net)
    B = _analizar(net2)
    ofi = best_new_office(net2, B["ap"], net2["office"], net2["new_office"])
    text_b = format_output(net2, B["res"], f"{name} (DESPUÉS de agregar nodos nuevos)",
                           B["farthest"], B["flow"])
    text_b += "\n" + format_route(B["ruta"], "PUNTO 6: Recorrido para muestreo (red actualizada, una oficina)")
    text_b += "\n" + format_expansion(net, net2, new_edges, A, B, A["ruta"], B["ruta"], ofi)
    print(text_b)
    with open(f"{name}_despues.txt", "w", encoding="utf-8") as f:
        f.write(text_b)
    plot_network(net2, B["res"], f"{name}_despues_a_red.png", f"{name} (después)")
    plot_sectors_farthest(net2, B["res"], B["farthest"],
                          f"{name}_despues_b_sectores.png", f"{name} (después)")
    plot_route(net2, B["ruta"], f"{name}_despues_c_recorrido.png", f"{name} (después)")
    plot_expanded(net2, B["res"], new_edges, f"{name}_despues_e_red_actualizada.png", name)
    plot_two_offices(net2, ofi["proposed"], f"{name}_despues_oficina_propuesta.png",
                     f"{name} - Dos ingenieros, oficina nueva PROPUESTA (nodo {ofi['proposed']['o2']})")
    if ofi["best"]["o2"] != ofi["proposed"]["o2"]:
        plot_two_offices(net2, ofi["best"], f"{name}_despues_oficina_mejor.png",
                         f"{name} - Dos ingenieros, MEJOR oficina nueva (nodo {ofi['best']['o2']})")

    return {"net": net, "antes": A, "net2": net2, "new_edges": new_edges,
            "despues": B, "oficina": ofi}
