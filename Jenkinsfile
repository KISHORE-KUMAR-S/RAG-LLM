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
        // Put your 12-digit AWS account id here. Leave empty to skip the ECR push.
        AWS_ACCOUNT    = ''
        AWS_REGION     = 'us-east-1'
        // ECR registry host, derived from the two values above.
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
                sh '''
                    docker build -t ${IMAGE_API}:${TAG} -t ${IMAGE_API}:latest .
                    docker build -t ${IMAGE_FRONTEND}:${TAG} -t ${IMAGE_FRONTEND}:latest \
                        --build-arg VITE_API_BASE=http://localhost:8001 \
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

        stage('Deploy (compose up)') {
            when { branch 'master' }
            steps {
                // Reuses the :latest images tagged in the build stage
                // (docker-compose.yml names them via image:). Needs .env
                // present on the Docker host next to docker-compose.yml.
                sh 'docker compose up -d'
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
