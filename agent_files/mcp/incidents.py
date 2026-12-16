import sys

from agent_files.mcp.custodian import main

if __name__ == "__main__":
    main("incidents", sys.argv[1:])
