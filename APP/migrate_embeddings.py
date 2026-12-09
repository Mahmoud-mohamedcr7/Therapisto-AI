from data.vector_store import (
    qdrant,
    COLLECTION_NAME,
    store_items,
    make_id,
)

SOURCE_COLLECTION = "Therapisto"
TARGET_COLLECTION = COLLECTION_NAME
BATCH_SIZE = 20


def main():
    if TARGET_COLLECTION != "Therapisto_ollama_embeddinggemma":
        raise RuntimeError("Unexpected target collection")

    if SOURCE_COLLECTION == TARGET_COLLECTION:
        raise RuntimeError("Source and target must be different")

    total = qdrant.count(
        collection_name=SOURCE_COLLECTION,
        exact=True,
    ).count

    offset = None
    processed = 0
    total_stored = 0

    print("Source:", SOURCE_COLLECTION)
    print("Target:", TARGET_COLLECTION)
    print("Total source points:", total)
    print("Starting migration...\n")

    while True:
        points, offset = qdrant.scroll(
            collection_name=SOURCE_COLLECTION,
            limit=BATCH_SIZE,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        items = []

        for point in points:
            payload = dict(point.payload or {})
            text = payload.pop("text")
            key = f"{payload['pmcid']}-{payload['chunk_index']}"

            if not isinstance(text, str) or not text.strip():
                raise RuntimeError(f"Invalid text: {point.id}")

            if str(make_id(key)) != str(point.id):
                raise RuntimeError(f"ID mismatch: {point.id}")

            items.append({
                "key": key,
                "text": text,
                "payload": payload,
            })

        if items:
            stored = store_items(items)
            total_stored += stored
            processed += len(items)

            progress = processed / total * 100

            print(
                f"Processed: {processed}/{total} "
                f"({progress:.2f}%) | "
                f"Newly stored: {total_stored}",
                flush=True,
            )

        if offset is None:
            break

    source_count = qdrant.count(
        collection_name=SOURCE_COLLECTION,
        exact=True,
    ).count

    target_count = qdrant.count(
        collection_name=TARGET_COLLECTION,
        exact=True,
    ).count

    print("\n--- Final Migration Report ---")
    print("Source points:", source_count)
    print("Target points:", target_count)
    print("Newly stored:", total_stored)

    if source_count == target_count == total:
        print("Migration completed successfully.")
    else:
        print("WARNING: Point counts do not match.")


if __name__ == "__main__":
    main()