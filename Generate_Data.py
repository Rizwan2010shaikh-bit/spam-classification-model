
import csv
import random
import time
from pathlib import Path

OUTPUT_FILE = Path("sms_spam_200MB.csv")
TARGET_SIZE_MB = 200
TARGET_BYTES = TARGET_SIZE_MB * 1024 * 1024

RANDOM_SEED = 42

SPAM_TEMPLATES = [
    "Congratulations! You have won {prize}. Claim your reward now at {url}.",
    "URGENT: Your account is selected for {prize}. Call {phone} to claim.",
    "You are a lucky winner of {amount}. Reply YES to receive your cash prize.",
    "Limited time offer! Get {discount}% discount on {product}. Visit {url}.",
    "Your mobile number has won {amount}. Send your details to {phone}.",
    "Final reminder: your free {prize} is waiting. Claim before midnight at {url}.",
    "Earn {amount} from home. No experience required. Call {phone} today.",
    "Exclusive deal: buy {product} and get {discount}% off. Order at {url}.",
    "Your parcel is on hold. Pay a small fee at {url} to release delivery.",
    "You have been approved for a quick loan of {amount}. Call {phone}.",
    "WINNER ALERT! Claim your {prize} now. Text CLAIM to {phone}.",
    "Your subscription will expire. Renew now using this link: {url}.",
]

HAM_TEMPLATES = [
    "Hi, are we still meeting {time} at {place}?",
    "Please call me when you reach {place}.",
    "I will send you the notes after class.",
    "Can you please share the {document} with me?",
    "Thanks for your help. I will see you {time}.",
    "I am travelling now and will call you later.",
    "Please remind me about the meeting tomorrow.",
    "The class starts at {time}. Do not be late.",
    "I have reached {place}. Where are you?",
    "Did you receive my previous message?",
    "Let's discuss the project after lunch.",
    "I will be home by {time}. Please wait for me.",
    "Your appointment is confirmed for {time} at {place}.",
    "Please bring the {document} when you come.",
    "Good morning! Hope you have a nice day.",
    "I am busy right now. I will message you later.",
]

PRIZES = [
    "a smartphone", "a gift voucher",
    "a holiday package", "a laptop",
    "a shopping voucher"
]

PRODUCTS = [
    "mobile phones", "shoes", "laptops",
    "internet plans", "home appliances"
]

PLACES = [
    "college", "station", "library",
    "office", "bus stop", "home"
]

DOCUMENTS = [
    "assignment", "project file", "PDF",
    "lecture notes", "report"
]

TIMES = [
    "10 AM", "2 PM", "this evening",
    "tomorrow morning", "after lunch"
]

URLS = [
    "www.example-offer.com",
    "www.sample-reward.net",
    "www.demo-deal.org"
]

PHONES = [
    "9000012345", "9111122222",
    "9222233333", "9333344444"
]

AMOUNTS = [
    "Rs. 5,000", "Rs. 10,000",
    "Rs. 25,000", "Rs. 50,000"
]


def make_message(label):

    if label == "spam":

        template = random.choice(SPAM_TEMPLATES)

        return template.format(
            prize=random.choice(PRIZES),
            url=random.choice(URLS),
            phone=random.choice(PHONES),
            amount=random.choice(AMOUNTS),
            discount=random.choice([20, 30, 40, 50, 60, 70]),
            product=random.choice(PRODUCTS)
        )

    else:

        template = random.choice(HAM_TEMPLATES)

        return template.format(
            time=random.choice(TIMES),
            place=random.choice(PLACES),
            document=random.choice(DOCUMENTS)
        )


def generate_dataset():

    random.seed(RANDOM_SEED)

    start_time = time.time()
    rows = 0

    print("Generating SMS Spam Dataset...")
    print("Target Size: 200 MB")

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        # CSV column names
        writer.writerow(["label", "message"])

        while True:

            # 35% Spam and 65% Normal Messages
            label = (
                "spam"
                if random.random() < 0.35
                else "ham"
            )

            message = make_message(label)

            row_start = file.tell()

            writer.writerow([label, message])

            row_end = file.tell()

            # Stop before exceeding target size
            if row_end > TARGET_BYTES:

                file.seek(row_start)
                file.truncate()
                break

            rows += 1

            if rows % 100000 == 0:

                elapsed = max(time.time() - start_time, 0.001)

                size_mb = file.tell() / (1024 * 1024)

                print(
                    f"Rows: {rows:,} | "
                    f"Size: {size_mb:.2f} MB | "
                    f"Speed: {rows / elapsed:.0f} rows/sec"
                )

    actual_size = OUTPUT_FILE.stat().st_size / (1024 * 1024)

    print("\nDataset Generation Completed!")
    print("--------------------------------")
    print(f"Total Rows: {rows:,}")
    print(f"File Size: {actual_size:.2f} MB")
    print(f"File Name: {OUTPUT_FILE}")
    print(f"Location: {OUTPUT_FILE.resolve()}")


if __name__ == "__main__":
    generate_dataset()
