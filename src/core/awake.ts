/** 모닥불 앞에 앉아 있을 때처럼 화면을 건드리지 않아도 휴대폰이 잠들지 않게 한다. */
export function keepAwake(): void {
  const request = () => {
    if (document.hidden) return;
    // 지원하지 않는 브라우저이거나 저전력 모드이면 거절될 수 있다. 그래도 노는 데에는 지장이 없다.
    navigator.wakeLock?.request('screen').catch(() => {});
  };
  request();
  // 다른 앱에 다녀오면 잠금이 풀리므로 다시 요청한다.
  document.addEventListener('visibilitychange', request);
}
