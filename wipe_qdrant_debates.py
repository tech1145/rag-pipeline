from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

client = QdrantClient(url="http://localhost:6333", timeout=90)
filt = Filter(must=[FieldCondition(key="sub", match=MatchValue(value="debates"))])
client.delete(collection_name="crucible", points_selector=filt)
print("Deleted all points where sub='debates' from collection 'crucible'.")
