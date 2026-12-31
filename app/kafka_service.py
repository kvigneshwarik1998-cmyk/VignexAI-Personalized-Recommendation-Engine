import json
from kafka import KafkaProducer

KAFKA_BOOTSTRAP_SERVERS = "localhost:9094"
TOPIC_NAME = "user-interactions"


def send_interaction_event(event):

    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda value: json.dumps(value).encode("utf-8")
    )

    try:
        future = producer.send(TOPIC_NAME, event)
        future.get(timeout=10)
        return True

    finally:
        producer.close()