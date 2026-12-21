# ResearchHub web image: build the React app with Node, then serve the static files with nginx.
#   docker compose build web

FROM node:26-alpine AS build
WORKDIR /app
# package files first: npm ci runs again only when a dependency changes
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
# Same address as the page itself: nginx forwards /api to the api service, so no CORS is needed.
ENV VITE_API_URL=/api/v1
RUN npm run build

FROM nginx:stable-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=5 \
    CMD ["wget", "-q", "--spider", "http://127.0.0.1/"]
