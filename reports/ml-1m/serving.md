# Serving benchmark

Client, server and everything else share one machine with 2 CPUs. One server process, 10 items per request, warm users drawn at random.

| Clients | Requests | p50 | p95 | p99 | Requests/s |
| --- | --- | --- | --- | --- | --- |
| 1 | 1000 | 5.5 ms | 7.6 ms | 36.9 ms | 166.4 |
| 4 | 1000 | 23.7 ms | 31.7 ms | 45.8 ms | 161.2 |
| 16 | 1000 | 103.6 ms | 160.6 ms | 2127.4 ms | 113.1 |

## Exact against approximate search

Top 100, one query at a time. Recall is the overlap with exact search.

| Vectors | Index | Recall | p50 | p95 | Build |
| --- | --- | --- | --- | --- | --- |
| als_2, 3883 items | exact | 1.000 | 0.1 ms | 0.6 ms | 0.1 s |
| als_2, 3883 items | hnsw, ef 128 | 0.999 | 0.1 ms | 0.4 ms | 1.5 s |
| als_2, 3883 items | hnsw, ef 512 | 1.000 | 0.3 ms | 0.3 ms | 0.4 s |
| two_tower_3, 3883 items | exact | 1.000 | 0.1 ms | 0.1 ms | 0.0 s |
| two_tower_3, 3883 items | hnsw, ef 128 | 0.831 | 0.1 ms | 0.1 ms | 0.2 s |
| two_tower_3, 3883 items | hnsw, ef 512 | 0.857 | 0.2 ms | 0.2 ms | 0.3 s |
| made-up vectors, 50000 items | exact | 1.000 | 0.4 ms | 0.5 ms | 0.0 s |
| made-up vectors, 50000 items | hnsw, ef 128 | 0.998 | 0.2 ms | 0.2 ms | 7.7 s |
| made-up vectors, 50000 items | hnsw, ef 512 | 1.000 | 0.4 ms | 0.6 ms | 7.4 s |
