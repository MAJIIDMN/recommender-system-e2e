# Serving benchmark

Client, server and everything else share one machine with 8 CPUs (Intel(R) Core(TM) i7-10510U CPU @ 1.80GHz). The load average over one minute was 2.39 before the start. One server process, 10 items per request, warm users drawn at random.

| Clients | Requests | p50 | p95 | p99 | Requests/s |
| --- | --- | --- | --- | --- | --- |
| 1 | 1000 | 4.9 ms | 5.8 ms | 6.0 ms | 199.9 |
| 4 | 1000 | 16.5 ms | 20.5 ms | 22.5 ms | 239.0 |
| 16 | 1000 | 81.2 ms | 119.9 ms | 144.8 ms | 188.0 |

## Exact against approximate search

Top 100, one query at a time. Recall is the overlap with exact search.

| Vectors | Index | Recall | p50 | p95 | Build |
| --- | --- | --- | --- | --- | --- |
| als_2, 3883 items | exact | 1.000 | 0.1 ms | 0.2 ms | 0.0 s |
| als_2, 3883 items | hnsw, ef 128 | 0.999 | 0.2 ms | 0.3 ms | 0.6 s |
| als_2, 3883 items | hnsw, ef 512 | 1.000 | 0.7 ms | 0.9 ms | 0.7 s |
| two_tower_3, 3883 items | exact | 1.000 | 0.2 ms | 0.3 ms | 0.0 s |
| two_tower_3, 3883 items | hnsw, ef 128 | 0.831 | 0.2 ms | 0.2 ms | 0.5 s |
| two_tower_3, 3883 items | hnsw, ef 512 | 0.857 | 0.5 ms | 0.6 ms | 0.5 s |
| made-up vectors, 50000 items | exact | 1.000 | 0.8 ms | 3.1 ms | 0.0 s |
| made-up vectors, 50000 items | hnsw, ef 128 | 0.998 | 0.2 ms | 0.2 ms | 13.8 s |
| made-up vectors, 50000 items | hnsw, ef 512 | 1.000 | 2.0 ms | 2.4 ms | 20.0 s |
