from app.cache import ResponseCache
import time

cache = ResponseCache(ttl_seconds=3)

print("=" * 50)
print("CACHE TEST")
print("=" * 50)

print("\n1. Cache miss")
print(cache.get("What is Python?"))

print("\n2. Store value")
cache.set("What is Python?", "Python is a programming language")
cache.set("What's Python?", "Python is a programming language")

print("\n3. Cache hit")
print(cache.get("What is Python?"))

print("\n4. Normalization")
print(cache.get("what is python?"))
print(cache.get("  WHAT IS PYTHON?  "))
print(cache.get("what's Python?"))
print(cache.get("What's Python?"))

print("\n5. Stats")
print(cache.stats)

print("\n6. Waiting for TTL expiry...")
time.sleep(4)

print(cache.get("What is Python?"))

print("\n7. Final Stats")
print(cache.stats)