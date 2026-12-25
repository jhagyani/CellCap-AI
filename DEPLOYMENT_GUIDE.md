# GitHub and Streamlit Community Cloud Deployment

## Important: choose the correct hosting service

CellCap AI is a Python/Streamlit application. GitHub stores the source code; **Streamlit Community Cloud** runs the application. GitHub Pages cannot run this Python application because it only hosts static websites.

## A. Create the GitHub repository

1. Sign in to https://github.com/.
2. Click **New repository**.
3. Repository name: `CellCap-AI`.
4. Add a description such as: `Predictive RAN Capacity Intelligence & Optimization Platform`.
5. Choose **Public** if you want it visible in your portfolio. Choose Private if you need to restrict source visibility.
6. Do not initialize the repository with a README, `.gitignore` or license because this folder already contains them.
7. Click **Create repository**.

## B. Upload the project folder using the GitHub website

This is the easiest method if you do not use Git locally.

1. Extract the GitHub-ready ZIP downloaded with this project.
2. Open the extracted `CellCap_AI_GitHub_Ready` folder.
3. Open your new empty GitHub repository in the browser.
4. Choose **Add file → Upload files**.
5. Drag the *contents* of `CellCap_AI_GitHub_Ready` into the upload area. Upload `app.py`, `requirements.txt`, `README.md`, `cellcap/`, `data/`, `tests/` and the other root files. Do not upload the outer folder as a nested directory.
6. Wait for uploads to finish.
7. Enter commit message: `Publish CellCap AI portfolio application`.
8. Click **Commit changes**.

If GitHub's browser uploader rejects a large file or many files, use GitHub Desktop or Git command-line instructions below.

## C. Alternative: publish using GitHub Desktop

1. Install GitHub Desktop from https://desktop.github.com/.
2. In GitHub Desktop choose **File → Add local repository**.
3. Select the extracted `CellCap_AI_GitHub_Ready` folder.
4. If prompted that it is not a Git repository, choose **create a repository** in that folder.
5. Set the repository name to `CellCap-AI`.
6. Commit all files with message `Publish CellCap AI portfolio application`.
7. Choose **Publish repository** and select Public or Private.
8. Confirm publication.

## D. Deploy the app on Streamlit Community Cloud

1. Open https://share.streamlit.io/ and sign in using the GitHub account that owns the repository.
2. Click **Create app** (or **New app**).
3. Select the `CellCap-AI` repository.
4. Select branch `main`.
5. Set the main file path to `app.py`.
6. In advanced settings, select Python 3.11.
7. Click **Deploy**.
8. Wait while Streamlit installs the dependencies from `requirements.txt` and starts the app.
9. Open the public URL shown by Streamlit.

## E. Verify the hosted application

- Confirm the app starts and the navigation tabs load.
- Confirm the bundled KPI sample workbook is available.
- Confirm the bundled site/cell inventory is loaded automatically from `data/CellCap_AI_Demo_Site_Cell_Inventory.xlsx`.
- Confirm the sidebar inventory upload can override the bundled inventory.
- Run a sample analysis and check the geospatial and predictive sections.

## F. Important hosting and data notes

- GitHub is the source-code repository; Streamlit Community Cloud is the application host.
- The hosted app's local filesystem is ephemeral. Do not rely on files created during a hosted session being retained after a restart or redeploy.
- Download action-tracker CSV files to preserve them. The hosted application does not provide a permanent multi-user database.
- The included KPI and inventory workbooks are synthetic demonstration data. Do not publish confidential operator, customer or personal data.
- Never commit API keys, passwords or tokens. Store optional secrets in Streamlit Community Cloud app settings.
- For a public portfolio deployment, clearly identify the project as a demonstration/decision-support prototype and retain the engineering limitations in the README.
