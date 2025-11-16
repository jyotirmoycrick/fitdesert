# migrate_face_encodings.py
import os, base64
from server import db  # or create a small connection using MONGO_URL
from face_utils import get_face_encodings_from_bytes
from dotenv import load_dotenv
load_dotenv()

async def run():
    members = await db.members.find({"photo": {"$exists": True}, "face_encoding": {"$exists": False}}).to_list(1000)
    for m in members:
        try:
            photo_b64 = m.get("photo")
            if not photo_b64:
                continue
            image_bytes = base64.b64decode(photo_b64)
            encs = get_face_encodings_from_bytes(image_bytes)
            if encs:
                encoding = encs[0]
                await db.members.update_one({"_id": m["_id"]}, {"$set": {"face_encoding": encoding}})
                print("Updated", m["_id"])
            else:
                print("No face for", m["_id"])
        except Exception as e:
            print("Error", m["_id"], e)

# run in async loop
import asyncio
asyncio.run(run())
