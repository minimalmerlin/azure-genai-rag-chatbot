import csv
import os
import uuid
from dotenv import load_dotenv
from azure.data.tables import TableServiceClient, TableEntity

load_dotenv()

connection_string = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
table_name = "azuregenaiqa"  # Azure Table names must be alphanumeric only, 3-63 chars

table_service = TableServiceClient.from_connection_string(conn_str=connection_string)

# Create table if it doesn't exist
try:
    table_service.create_table(table_name)
    print(f"✓ Table '{table_name}' created successfully")
except Exception as e:
    print(f"ℹ Table already exists or error: {e}")

# Find CSV file in the same directory as the script
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_file_path = os.path.join(script_dir, "azure_genai_end_to_end_qa.csv")

if not os.path.exists(csv_file_path):
    print(f"❌ Error: CSV file not found at {csv_file_path}")
    exit(1)

table_client = table_service.get_table_client(table_name)
inserted_count = 0

with open(csv_file_path, encoding='utf-8') as file:
    reader = csv.DictReader(file)
    for idx, row in enumerate(reader, 1):
        try:
            # Create entity with auto-generated keys
            entity = TableEntity()
            entity["PartitionKey"] = "GenAI"  # Common partition for all entries
            entity["RowKey"] = str(uuid.uuid4())  # Unique ID for each row
            entity["Question"] = row["Frage"]
            entity["Answer"] = row["Antwort"]
            
            table_client.create_entity(entity=entity)
            inserted_count += 1
            print(f"✓ Row {idx}: '{row['Frage'][:50]}...' inserted")
        except Exception as e:
            print(f"❌ Row {idx} failed: {e}")

print(f"\n{'='*60}")
print(f"✓ Data insertion completed: {inserted_count} rows inserted successfully")
print(f"{'='*60}")
