"""Mock job-search MCP server. Returns recorded job postings."""

from mcp.server.mcpserver import MCPServer

from common import load_data, serve

JOBS = {job["id"]: job for job in load_data("jobs.json")}

mcp = MCPServer(
    name="jobs",
    instructions="Search a fixed set of job postings and get their details.",
)


@mcp.tool()
def search_jobs(keyword: str = "", remote_only: bool = False) -> list[dict]:
    """Search job postings by keyword (matched against title and skills).

    Leave keyword empty to list all jobs. Set remote_only to true to return
    only remote jobs. Returns short summaries; use get_job for full details.
    """
    kw = keyword.strip().lower()
    results = []
    for job in JOBS.values():
        haystack = " ".join([job["title"], *job["skills"]]).lower()
        if kw and kw not in haystack:
            continue
        if remote_only and not job["remote"]:
            continue
        results.append(
            {
                "id": job["id"],
                "title": job["title"],
                "company": job["company"],
                "location": job["location"],
                "remote": job["remote"],
            }
        )
    return results


@mcp.tool()
def get_job(job_id: str) -> dict:
    """Get full details for one job posting by its ID (for example JOB-101),
    including skills, salary range, and description."""
    job = JOBS.get(job_id.strip().upper())
    if job is None:
        return {"error": f"No job with id '{job_id}'"}
    return job


if __name__ == "__main__":
    serve(mcp, default_port=8001)
