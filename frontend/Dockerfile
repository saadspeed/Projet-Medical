FROM node:24-alpine AS builder

WORKDIR /app

COPY package.json package-lock.json ./

RUN npm ci

COPY . .

RUN npm run build

FROM node:24-alpine AS production

ENV NODE_ENV=production \
    HOST=0.0.0.0 \
    PORT=4173

WORKDIR /app

COPY --from=builder /app/dist ./dist
COPY --from=builder /app/server ./server

USER node

EXPOSE 4173

CMD ["node", "server/server.mjs"]
