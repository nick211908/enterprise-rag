type TokenGetter = () => Promise<string | null>

let activeTokenGetter: TokenGetter | null = null

export function registerTokenGetter(getter: TokenGetter | null): void {
  activeTokenGetter = getter
}

export async function getAuthToken(): Promise<string | null> {
  if (!activeTokenGetter) return null
  try {
    return await activeTokenGetter()
  } catch {
    return null
  }
}
