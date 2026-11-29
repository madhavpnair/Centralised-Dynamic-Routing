from heapdict import heapdict

INF = float('inf')


def DynamicSWSF_FP(N, E, Pred, U, d, sink):

    min_heap = heapdict()
    rhs = [INF] * len(N)

    # sink has a distance of zero
    rhs[sink] = 0

    # add inconsistent vertices to heap
    # sink can never be in U
    for u in U:
        rhs[u] = INF

        for (v, w) in E[u]:
            rhs[u] = min(rhs[u], d[v] + w)

        if rhs[u] != d[u]:
            min_heap[u] = min(rhs[u], d[u])

    # process heap
    while len(min_heap) > 0:

        u, dist_u = min_heap.popitem()

        if rhs[u] < d[u]:
            # u is over-consistent
            d[u] = rhs[u]

            # update predecessors of u
            for (v, w) in Pred[u]:

                rhs[v] = INF

                for (x, w_vx) in E[v]:
                    rhs[v] = min(rhs[v], d[x] + w_vx)

                if rhs[v] != d[v]:
                    min_heap[v] = min(rhs[v], d[v])
                else:
                    if v in min_heap:
                        del min_heap[v]

        else:
            # u is under-consistent
            d[u] = INF

            # update u and its predecessors
            for v in [u] + [p for (p, w) in Pred[u]]:

                rhs[v] = INF if v != sink else 0

                for (x, w_vx) in E[v]:
                    rhs[v] = min(rhs[v], d[x] + w_vx)

                if rhs[v] != d[v]:
                    min_heap[v] = min(rhs[v], d[v])
                else:
                    if v in min_heap:
                        del min_heap[v]

    return d