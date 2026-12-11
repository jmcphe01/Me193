import time

from mqttlib import MQTTClient

TOPIC = "ME193/Rogers"

def on_message(topic, payload):
    print(f"Got it back: [{topic}] {payload}")


with MQTTClient() as client:
    while True:
        client.subscribe(TOPIC, on_message)
        time.sleep(1)  # give the subscription time to reach the broker

        client.publish(TOPIC, "1")
        print(f"Published 'hello world' to '{TOPIC}' on test.mosquitto.org")

        time.sleep(1)  # give the message time to come back before disconnecting
# Erica wants to get a tattoo of the Navier Stokes equation - should she do it in indicial notation (1) or vector notation (2)?  Vote by posting a number to the topic ME193/Rogers