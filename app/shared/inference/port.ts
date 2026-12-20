import { ServerError } from './errors.ts';

export async function checkLocalPort(net: typeof import('node:net'), port: number, host = '127.0.0.1') {
  await new Promise<void>((resolve, reject) => {
    const server = net.createServer(socket => socket.destroy());
    server.once('error', (error: NodeJS.ErrnoException) => {
      if (error.code === 'EADDRINUSE') {
        reject(new ServerError(409, 'listener_port_in_use', `The server port ${port} is already in use. Close the other service or choose a different port.`));
      } else if (error.code === 'EACCES') {
        reject(new ServerError(403, 'listener_permission_denied', `Permission denied for the server port ${port}. Choose a different port.`));
      } else {
        reject(new ServerError(400, 'listener_change_failed', `Could not use the server port ${port}`));
      }
    });
    server.listen({ host, port }, () => server.close(() => { resolve(); }));
  });
}
