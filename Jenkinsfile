// CI/CD pipeline for production-rag-llm.
// Backend: uv + pytest. Frontend: npm lint/typecheck/build. Then docker images.
// Requires a Jenkins agent with Docker available (see jenkins/docker-compose.yml).

pipeline {
    agent any

    options {
        timestamps()
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '20'))
        timeout(time: 30, unit: 'MINUTES')
    }

    environment {
        // --- Amazon ECR ---
        // AWS_ACCOUNT (12-digit account id) and PUBLIC_HOST (the EC2 instance's
        // public DNS/IP) are NOT committed here. Set them as Jenkins global
        // environment variables: Manage Jenkins -> System -> Global properties
        // -> "Environment variables". When AWS_ACCOUNT is unset the ECR push and
        // deploy stages are skipped (see their `when` guards). PUBLIC_HOST falls
        // back to "localhost" for local runs.
        AWS_REGION     = 'us-east-1'
        // ECR registry host. env.AWS_ACCOUNT comes from the global env var above.
        ECR_REGISTRY   = "${env.AWS_ACCOUNT}.dkr.ecr.${env.AWS_REGION}.amazonaws.com"

        // Repo names double as ECR repository names (slashes are allowed).
        IMAGE_API      = 'production-rag-llm/agent-api'
        IMAGE_FRONTEND = 'production-rag-llm/frontend'
        TAG            = "${env.GIT_COMMIT?.take(7) ?: env.BUILD_NUMBER}"
    }

    stages {

        stage('Test & lint') {
            parallel {
                stage('Backend: test') {
                    agent {
                        docker {
                            image 'ghcr.io/astral-sh/uv:python3.12-bookworm-slim'
                            // uv cache survives between builds
                            args '-v uv_cache:/root/.cache/uv'
                            reuseNode true
                        }
                    }
                    steps {
                        sh '''
                            uv sync --frozen
                            uv run pytest tests/ -v --junitxml=pytest-report.xml
                        '''
                    }
                    post {
                        always {
                            junit allowEmptyResults: true, testResults: 'pytest-report.xml'
                        }
                    }
                }

                stage('Frontend: lint + typecheck + build') {
                    agent {
                        docker {
                            image 'node:22-bookworm-slim'
                            args '-v npm_cache:/root/.npm'
                            reuseNode true
                        }
                    }
                    steps {
                        dir('frontend') {
                            sh '''
                                npm ci
                                npm run lint
                                npm run typecheck
                                npm run build
                            '''
                        }
                    }
                }
            }
        }

        stage('Docker: build images') {
            steps {
                // VITE_API_BASE is baked into the frontend bundle at build time,
                // so the EC2 public host must be supplied here (not just at
                // compose-up). PUBLIC_HOST is a Jenkins global env var; it falls
                // back to localhost for local/dev builds.
                sh '''
                    docker build -t ${IMAGE_API}:${TAG} -t ${IMAGE_API}:latest .
                    docker build -t ${IMAGE_FRONTEND}:${TAG} -t ${IMAGE_FRONTEND}:latest \
                        --build-arg VITE_API_BASE=http://${PUBLIC_HOST:-localhost}:8001 \
                        ./frontend
                '''
            }
        }

        stage('Docker: push to ECR') {
            when {
                allOf {
                    branch 'master'
                    expression { env.AWS_ACCOUNT?.trim() }
                }
            }
            steps {
                // AWS auth: this binds an "AWS access key / secret" credential.
                // Create it in Jenkins: Manage Jenkins -> Credentials, kind
                // "Username with password", id "aws-creds", username = access key
                // id, password = secret access key. The IAM user/role needs
                // ecr:GetAuthorizationToken, ecr:DescribeRepositories,
                // ecr:CreateRepository, and push perms (BatchCheckLayerAvailability,
                // InitiateLayerUpload, UploadLayerPart, CompleteLayerUpload, PutImage).
                //
                // If Jenkins runs on EC2 with an instance profile granting the
                // above, delete the withCredentials wrapper — the CLI picks up
                // the role automatically.
                withCredentials([usernamePassword(
                    credentialsId: 'aws-creds',
                    usernameVariable: 'AWS_ACCESS_KEY_ID',
                    passwordVariable: 'AWS_SECRET_ACCESS_KEY'
                )]) {
                    sh '''
                        set -e

                        # Authenticate Docker to the ECR registry.
                        aws ecr get-login-password --region "$AWS_REGION" \
                            | docker login --username AWS --password-stdin "$ECR_REGISTRY"

                        # Ensure both repositories exist (no-op after the first run).
                        for repo in "$IMAGE_API" "$IMAGE_FRONTEND"; do
                            aws ecr describe-repositories --region "$AWS_REGION" \
                                --repository-names "$repo" >/dev/null 2>&1 \
                            || aws ecr create-repository --region "$AWS_REGION" \
                                --repository-name "$repo" >/dev/null
                        done

                        # Re-tag the locally built images to the ECR namespace and push
                        # both the commit tag and :latest.
                        for img in "$IMAGE_API" "$IMAGE_FRONTEND"; do
                            docker tag ${img}:${TAG}    ${ECR_REGISTRY}/${img}:${TAG}
                            docker tag ${img}:latest    ${ECR_REGISTRY}/${img}:latest
                            docker push ${ECR_REGISTRY}/${img}:${TAG}
                            docker push ${ECR_REGISTRY}/${img}:latest
                        done

                        docker logout "$ECR_REGISTRY"
                    '''
                }
            }
        }

        stage('Deploy (compose up on this EC2 host)') {
            when {
                allOf {
                    branch 'master'
                    expression { env.AWS_ACCOUNT?.trim() }
                }
            }
            steps {
                // Jenkins runs ON the EC2 deploy host. Pull the images just
                // pushed to ECR and (re)start the stack. docker-compose.yml's
                // image: refs default to local names but honour the
                // AGENT_API_IMAGE / FRONTEND_IMAGE overrides set below, so
                // --no-build runs the pulled ECR images rather than rebuilding.
                // .env must exist on this host next to docker-compose.yml.
                withCredentials([usernamePassword(
                    credentialsId: 'aws-creds',
                    usernameVariable: 'AWS_ACCESS_KEY_ID',
                    passwordVariable: 'AWS_SECRET_ACCESS_KEY'
                )]) {
                    sh '''
                        set -e

                        aws ecr get-login-password --region "$AWS_REGION" \
                            | docker login --username AWS --password-stdin "$ECR_REGISTRY"

                        export AGENT_API_IMAGE="${ECR_REGISTRY}/${IMAGE_API}:${TAG}"
                        export FRONTEND_IMAGE="${ECR_REGISTRY}/${IMAGE_FRONTEND}:${TAG}"
                        export PUBLIC_HOST="${PUBLIC_HOST:-localhost}"

                        docker compose pull
                        docker compose up -d --no-build --remove-orphans

                        docker logout "$ECR_REGISTRY"
                    '''
                }
            }
        }
    }

    post {
        failure {
            echo "Build failed: ${env.BUILD_URL}"
        }
        cleanup {
            // Age filter keeps recent layers as build cache for the next run.
            sh 'docker image prune -f --filter "until=168h" || true'
        }
    }
}
