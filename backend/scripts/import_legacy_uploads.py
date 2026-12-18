"""
Purane backend/uploads/*.csv ko kisi user ke workspace me datasets ki tarah import karo.
Original files copy hoti hain (move nahi). Dobara chalane pe same naam wali files skip.

    python -m scripts.import_legacy_uploads --email you@example.com
    python -m scripts.import_legacy_uploads --email you@example.com --workspace Default --source uploads
"""

import argparse
import sys
from pathlib import Path

from sqlalchemy import select

from app.db.session import get_sessionmaker
from app.models import Dataset, Organization, OrganizationMember, User, Workspace
from app.repositories.tenant import TenantContext
from app.services import datasets as dataset_service


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--email", required=True, help="Account that will own the datasets")
    parser.add_argument("--workspace", default="Default")
    parser.add_argument("--source", default="uploads", type=Path)
    args = parser.parse_args()

    files = sorted(p for p in args.source.glob("*.csv") if p.is_file())
    if not files:
        print(f"No CSV files in {args.source.resolve()}")
        return 0

    with get_sessionmaker()() as db:
        user = db.scalar(select(User).where(User.email == args.email.lower()))
        if user is None:
            print(f"No user with email {args.email}. Register in the app first.")
            return 1

        row = db.execute(
            select(OrganizationMember, Organization, Workspace)
            .join(Organization, Organization.id == OrganizationMember.organization_id)
            .join(Workspace, Workspace.organization_id == Organization.id)
            .where(OrganizationMember.user_id == user.id, Workspace.name == args.workspace)
            .order_by(OrganizationMember.created_at)
        ).first()
        if row is None:
            print(f"Workspace '{args.workspace}' not found for {args.email}")
            return 1

        member, organization, workspace = row
        ctx = TenantContext(user=user, organization=organization, role=member.role, workspace=workspace)

        for path in files:
            exists = db.scalar(
                select(Dataset.id).where(Dataset.workspace_id == workspace.id, Dataset.name == path.name)
            )
            if exists:
                print(f"skip   {path.name} (already imported)")
                continue

            with open(path, "rb") as stream:
                dataset = dataset_service.upload(db, ctx, filename=path.name, stream=stream, project_id=None, ip=None)
            db.commit()
            print(f"import {path.name} -> dataset {dataset.id}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
