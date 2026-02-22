from logging import error, info
from ingest.vector_store import LocalVectorIngestionWorkflow, Result
import os
import asyncio


async def main():
    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

    data_dir = os.path.join(ROOT_DIR, "data_sources")
    output_dir = os.path.join(ROOT_DIR, "db_output")
    wf = LocalVectorIngestionWorkflow()

    result: Result = await wf.run(data_dir=data_dir, output_dir=output_dir)

    if not result.ok:
        error(f"Ingest pipeline failed with error: {result.error}")
    else:
        info("Ingestion pipeline completed successfully")


if __name__ == "__main__":
    asyncio.run(main=main())
