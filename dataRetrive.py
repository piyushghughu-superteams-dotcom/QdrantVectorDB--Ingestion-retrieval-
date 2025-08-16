from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer

client = QdrantClient(host="localhost", port=6333)

model = SentenceTransformer("all-MiniLM-L6-v2")

user_query = "Find the red hanging heart t-light holder"
query_vector = model.encode(user_query).tolist()

# filter_params = Filter(
#     must=[
#         FieldCondition(
#             key="Description",
#             match=MatchValue(value="RED HANGING HEART T-LIGHT HOLDER")
#         )
#     ]
# )

query_points = client.query_points(
    collection_name="ecommerce",
    query=query_vector,        
    # query_filter=filter_params,
    limit=5
)

for point in query_points.points:
    if isinstance(point, tuple):
        point_id, payload, score = point
        print(payload)
    else:
        print(point.payload)