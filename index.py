from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
from sentence_transformers import SentenceTransformer
import csv
client = QdrantClient(host="localhost", port=6333)

def create_embeded_text(invoiceNo,stockcode,description,quantity,invoiceDate,unitPrice, customerID, country):
    return f"invoiceNo:{invoiceNo} | stockcode:{stockcode} | description:{description} | quantity:{quantity} | invoiceDate:{invoiceDate} | unitPrice:{unitPrice} | customerID:{customerID} |  country:{country}"

if not client.collection_exists("ecommerce"):
   client.create_collection(
      collection_name="ecommerce",
      vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    #   Euclidean → compares actual straight-line distance between points (length + direction matter).
    #   Cosine → ignores length, focuses only on direction (angle).
   )

model = SentenceTransformer('all-MiniLM-L6-v2')


csv_file = "data/data.csv"


def get_embedding(text):
    vectors = model.encode(text)
    return vectors.tolist()

points = []
with open(csv_file, newline='', encoding='utf-8') as csvfile:
    reader = csv.DictReader(csvfile)
    for i, row in enumerate(reader):
        if i >= 100:
            break
        embedded_text = create_embeded_text(
            row['InvoiceNo'],
            row['StockCode'],
            row['Description'],
            row['Quantity'],
            row['InvoiceDate'],
            row['UnitPrice'],
            row['CustomerID'],
            row['Country']
        )
        vector = get_embedding(embedded_text)
        points.append({
            "id": i,
            "vector": vector,
            "payload": {
                "embedded_text": embedded_text,
                "InvoiceNo": row['InvoiceNo'],
                "StockCode": row['StockCode'],
                "Description": row['Description'],
                "Quantity": row['Quantity'],
                "InvoiceDate": row['InvoiceDate'],
                "UnitPrice": row['UnitPrice'],
                "CustomerID": row['CustomerID'],
                "Country": row['Country'],
            }
        })

client.upsert(
    collection_name="ecommerce",
    points=points
)
