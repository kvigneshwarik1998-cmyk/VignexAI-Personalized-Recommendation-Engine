
import json
from kafka import KafkaConsumer

from app.database import get_connection

consumer = KafkaConsumer(
    "user-interactions",
    bootstrap_servers="localhost:9094",
    auto_offset_reset="earliest",
    enable_auto_commit=True,
    group_id="vignexai-interaction-consumer",
    value_deserializer=lambda value: json.loads(value.decode("utf-8"))
)

print("Kafka Consumer started. Waiting for events...")

try:
    for message in consumer:
        event = message.value

        connection = get_connection()
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO interactions (user_id, item_id, action)
            VALUES (%s, %s, %s)
            ON CONFLICT (user_id, item_id, action) DO NOTHING
        """, (
            int(event["user_id"]),
            int(event["item_id"]),
            event["action"]
        ))

        connection.commit()
        cursor.close()
        connection.close()

        print("Event saved to PostgreSQL:", event)

except KeyboardInterrupt:
    print("Consumer stopped.")

finally:
    consumer.close()
