# Retrieval Benchmark

Command used:

```powershell
.\.venv\Scripts\python -m rag_assessment.benchmark
```

## Summary

The sentence-transformer plus FAISS version performs better than the earlier lightweight baseline. Raw search already finds the right primary chunk for all three benchmark queries, and the AI-enhanced retrieval path improves confidence further by increasing the top similarity score and, in two cases, improving the secondary supporting chunks.

## Output

```json
[
  {
    "query": "How does the system handle peak load?",
    "strategy_a_raw_vector_search": [
      {
        "id": "chunk_2",
        "title": "Burst traffic and autoscaling",
        "score": 0.5726
      },
      {
        "id": "chunk_6",
        "title": "Multi-region resilience",
        "score": 0.313
      },
      {
        "id": "chunk_1",
        "title": "API gateway and request shaping",
        "score": 0.3052
      }
    ],
    "strategy_b_ai_enhanced_retrieval": {
      "expanded_query": "How does the system handle peak load? autoscaling burst traffic queue buffering cache load balancer backpressure rate limiting throughput",
      "results": [
        {
          "id": "chunk_2",
          "title": "Burst traffic and autoscaling",
          "score": 0.7574
        },
        {
          "id": "chunk_1",
          "title": "API gateway and request shaping",
          "score": 0.4345
        },
        {
          "id": "chunk_7",
          "title": "Search indexing pipeline",
          "score": 0.3937
        }
      ]
    }
  },
  {
    "query": "What makes deployments safe when a new version is released?",
    "strategy_a_raw_vector_search": [
      {
        "id": "chunk_3",
        "title": "Deployment safety controls",
        "score": 0.7673
      },
      {
        "id": "chunk_8",
        "title": "Authentication and secret handling",
        "score": 0.3027
      },
      {
        "id": "chunk_6",
        "title": "Multi-region resilience",
        "score": 0.2778
      }
    ],
    "strategy_b_ai_enhanced_retrieval": {
      "expanded_query": "What makes deployments safe when a new version is released? canary deployment health checks feature flags rollback release safety",
      "results": [
        {
          "id": "chunk_3",
          "title": "Deployment safety controls",
          "score": 0.8758
        },
        {
          "id": "chunk_6",
          "title": "Multi-region resilience",
          "score": 0.3175
        },
        {
          "id": "chunk_8",
          "title": "Authentication and secret handling",
          "score": 0.2671
        }
      ]
    }
  },
  {
    "query": "How does the platform recover from a regional failure?",
    "strategy_a_raw_vector_search": [
      {
        "id": "chunk_6",
        "title": "Multi-region resilience",
        "score": 0.631
      },
      {
        "id": "chunk_3",
        "title": "Deployment safety controls",
        "score": 0.351
      },
      {
        "id": "chunk_5",
        "title": "Data durability and backup",
        "score": 0.2863
      }
    ],
    "strategy_b_ai_enhanced_retrieval": {
      "expanded_query": "How does the platform recover from a regional failure? multi-region failover replication backups circuit breakers retry disaster recovery",
      "results": [
        {
          "id": "chunk_6",
          "title": "Multi-region resilience",
          "score": 0.7868
        },
        {
          "id": "chunk_5",
          "title": "Data durability and backup",
          "score": 0.3417
        },
        {
          "id": "chunk_3",
          "title": "Deployment safety controls",
          "score": 0.3161
        }
      ]
    }
  }
]
```
