# Executing Code
When running purely backend code, use the python environment .venv/bin/python.

# if you need the vectorstore running:
Start the vectorstore with:
docker-compose up -d qdrant

# if you want to use both the vectorstore and the API server:
Start both with:
docker-compose up -d


# General Notes

Write code with the assumption that packages will be installed.

Write code with the assumption that you will only be handling the current API versions of a packages, DO NOT
SUPPORT BACKWARD COMPATIBILITY unless explicitly asked for.
