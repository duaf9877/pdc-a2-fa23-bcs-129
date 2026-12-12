# Setup order (not part of the graded layout; delete if you like)

## A. After the Kaggle training run finishes
1. Download model.pt, metrics.json, classes.json, epoch_times.json from the run's Output tab.
2. Edit metrics.json: set  "model_version": "build-0"   (so a later Jenkins build-N never equals it).
3. Put model.pt, metrics.json, classes.json in the repo root, then:
   docker build -t dua9875/fa23-bcs-129-food101:latest -t dua9875/fa23-bcs-129-food101:build-0 .
   docker run -p 8000:8000 dua9875/fa23-bcs-129-food101:latest   # test /accuracy and /predict
   docker login -u dua9875     (paste the token)
   docker push dua9875/fa23-bcs-129-food101:latest
   docker push dua9875/fa23-bcs-129-food101:build-0

## B. Two private Kaggle datasets (kaggle.com -> Datasets -> New Dataset)
- fa23-bcs-129-ckpt     : upload model.pt + metrics.json (the build-0 versions)
- fa23-bcs-129-batches  : upload any tiny placeholder, e.g. batch_00.csv containing "image_id,label"
Both must be PRIVATE and have exactly these slugs.

## C. EC2 (Ubuntu 22.04, t3.medium or bigger, ports 22/8000/8080 open)
sudo apt update && sudo apt install -y docker.io openjdk-17-jre python3-venv git curl
sudo python3 -m venv /opt/kaggle-venv && sudo /opt/kaggle-venv/bin/pip install kaggle
# Jenkins: follow https://www.jenkins.io/doc/book/installing/linux/#debianubuntu (the signing-key URL changes)
sudo usermod -aG docker jenkins && sudo systemctl restart jenkins
sudo docker run -d --name food101 --restart always -p 8000:8000 dua9875/fa23-bcs-129-food101:latest

## D. Jenkins
- Credentials: KAGGLE_USERNAME (secret text), KAGGLE_KEY (secret text), Docker Hub (username + token)
- Freestyle job: SCM Git = your repo (full clone, NOT shallow), trigger "GitHub hook trigger for GITScm polling"
- Build Environment: "Use secret text(s) or file(s)": KAGGLE_USERNAME, KAGGLE_KEY, and a
  username/password binding with variables DH_USER / DH_TOKEN
- Build step: Execute shell -> paste ci/jenkins_build.sh
- GitHub webhook: http://<jenkins-ip>:8080/github-webhook/  (content type application/json)
- Manage Jenkins -> Security -> Authorization: Logged-in users can do anything + Allow anonymous read access
