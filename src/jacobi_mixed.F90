! Mixed-precision Jacobi solver for the 2D Poisson equation, by iterative
! refinement (defect correction). Same problem as jacobi_poisson.F90:
!   -Laplace(u) = f on the unit square, u = 0 on the boundary,
!   f = sin(2 pi x) sin(2 pi y), exact u = f / (8 pi^2).
!
! Each outer cycle:
!   1. FP64: residual  r = h^2 f - A u   (A = 5-point stencil, scaled by h^2)
!   2. scale r by s = max|r| so that the FP32 data are O(1), convert to FP32
!   3. FP32: `inner` Jacobi sweeps on  A c = r/s  starting from c = 0
!   4. FP64: u <- u + s * c
! The solution u and the residual stay in FP64; only the heavy sweeps are FP32.
! Because the correction is rescaled at every cycle, the FP32 rounding error is
! relative to the (shrinking) correction, not to u: the iteration is no longer
! stalled by single-precision rounding.
! In exact arithmetic this is the same iteration as plain Jacobi, so the number
! of sweeps is the same as in the FP64 build.
!
! Usage: ./jacobi_mixed [N] [iterations] [out_file] [ref_file] [inner]
!   N           interior nodes per direction (default 100)
!   iterations  total number of FP32 sweeps; 0 or "-" = default 8*(N+1)^2
!               (same as the FP64 and FP32 builds); rounded up to whole cycles
!   out_file    write the solution (FP64, raw stream); "-" = skip
!   ref_file    solution file of a reference run; "-" = none
!   inner       FP32 sweeps per cycle, even (default 500)
! Output: one CSV line, same columns as the other builds, precision = MIX
!   precision,N,iterations,last_update,l2_exact,max_exact,l2_ref,time_s,Mupdates_per_s
! For MIX, last_update = max|correction| applied in the last cycle, and
! Mupdates_per_s counts FP32 sweeps only (residual work is included in time_s).

module mixed_kernels_mod
  use, intrinsic :: iso_fortran_env, only: real32, real64
  implicit none
contains

  ! One FP32 Jacobi sweep on the correction equation (g holds the scaled residual)
  subroutine sweep32(n, cin, cout, g)
    integer, intent(in) :: n
    real(real32), intent(in)    :: cin(0:,0:), g(0:,0:)
    real(real32), intent(inout) :: cout(0:,0:)
    integer :: i, j
    do j = 1, n
      do i = 1, n
        cout(i,j) = 0.25_real32 * (cin(i-1,j) + cin(i+1,j) + cin(i,j-1) + cin(i,j+1) + g(i,j))
      end do
    end do
  end subroutine sweep32

  ! FP64 residual of the h^2-scaled system: rr = h^2 f - (4u - neighbours)
  subroutine residual64(n, u, g64, rr)
    integer, intent(in) :: n
    real(real64), intent(in)    :: u(0:,0:), g64(0:,0:)
    real(real64), intent(inout) :: rr(0:,0:)
    integer :: i, j
    do j = 1, n
      do i = 1, n
        rr(i,j) = g64(i,j) - (4.0_real64*u(i,j) - u(i-1,j) - u(i+1,j) - u(i,j-1) - u(i,j+1))
      end do
    end do
  end subroutine residual64

end module mixed_kernels_mod

program jacobi_mixed
  use, intrinsic :: iso_fortran_env, only: real32, real64, int64
  use mixed_kernels_mod
  implicit none

  integer :: n, n_iter, inner, n_cycles, cyc, k, i, j, u_io
  real(real64) :: h, x, y, pi, uex, d, l2, linf, t_s, mups, last_update, l2ref, s
  real(real64), allocatable :: u(:,:), g64(:,:), rr(:,:), ref(:,:)
  real(real32), allocatable :: c(:,:), cb(:,:), g32(:,:)
  integer(int64) :: c0, c1, rate
  character(len=256) :: arg, out_file, ref_file
  character(len=12) :: ref_txt

  ! ---- command line --------------------------------------------------
  n = 100
  if (command_argument_count() >= 1) then
    call get_command_argument(1, arg); read(arg, *) n
  end if
  n_iter = 0
  if (command_argument_count() >= 2) then
    call get_command_argument(2, arg)
    if (trim(arg) /= "-") read(arg, *) n_iter
  end if
  if (n_iter <= 0) n_iter = 8 * (n + 1)**2
  out_file = "-";  ref_file = "-"
  if (command_argument_count() >= 3) call get_command_argument(3, out_file)
  if (command_argument_count() >= 4) call get_command_argument(4, ref_file)
  inner = 500
  if (command_argument_count() >= 5) then
    call get_command_argument(5, arg); read(arg, *) inner
  end if
  inner = max(2, 2 * ((inner + 1) / 2))            ! even: sweeps are done in pairs
  n_cycles = (n_iter + inner - 1) / inner
  n_iter   = n_cycles * inner

  pi = 4.0_real64 * atan(1.0_real64)
  h  = 1.0_real64 / real(n + 1, real64)

  ! ---- setup ---------------------------------------------------------
  allocate(u(0:n+1,0:n+1), g64(0:n+1,0:n+1), rr(0:n+1,0:n+1))
  allocate(c(0:n+1,0:n+1), cb(0:n+1,0:n+1), g32(0:n+1,0:n+1))
  u = 0.0_real64;  g64 = 0.0_real64;  rr = 0.0_real64
  c = 0.0_real32;  cb = 0.0_real32;   g32 = 0.0_real32
  do j = 1, n
    y = real(j, real64) * h
    do i = 1, n
      x = real(i, real64) * h
      g64(i,j) = h * h * sin(2.0_real64*pi*x) * sin(2.0_real64*pi*y)
    end do
  end do

  ! ---- iterative refinement ------------------------------------------
  last_update = 0.0_real64
  call system_clock(c0, rate)
  do cyc = 1, n_cycles
    call residual64(n, u, g64, rr)
    s = maxval(abs(rr(1:n,1:n)))
    if (s <= tiny(s)) exit                         ! exact fixed point reached
    g32(1:n,1:n) = real(rr(1:n,1:n) / s, real32)   ! scaled residual, O(1)
    c = 0.0_real32;  cb = 0.0_real32
    do k = 1, inner, 2
      call sweep32(n, c,  cb, g32)
      call sweep32(n, cb, c,  g32)
    end do
    u(1:n,1:n) = u(1:n,1:n) + s * real(c(1:n,1:n), real64)
    last_update = s * real(maxval(abs(c(1:n,1:n))), real64)
  end do
  call system_clock(c1)
  t_s = real(c1 - c0, real64) / real(rate, real64)

  ! ---- error vs exact solution (FP64) --------------------------------
  l2 = 0.0_real64;  linf = 0.0_real64
  do j = 1, n
    y = real(j, real64) * h
    do i = 1, n
      x = real(i, real64) * h
      uex = sin(2.0_real64*pi*x) * sin(2.0_real64*pi*y) / (8.0_real64*pi*pi)
      d = u(i,j) - uex
      l2 = l2 + d*d
      linf = max(linf, abs(d))
    end do
  end do
  l2 = h * sqrt(l2)

  ! ---- optional: save the solution / compare with a reference run -----
  if (trim(out_file) /= "-") then
    open(newunit=u_io, file=trim(out_file), access="stream", form="unformatted", &
         status="replace", action="write")
    write(u_io) u(1:n,1:n)
    close(u_io)
  end if
  ref_txt = "NA"
  if (trim(ref_file) /= "-") then
    allocate(ref(n,n))
    open(newunit=u_io, file=trim(ref_file), access="stream", form="unformatted", &
         status="old", action="read")
    read(u_io) ref
    close(u_io)
    l2ref = h * sqrt(sum((u(1:n,1:n) - ref)**2))
    write(ref_txt, '(ES11.4)') l2ref
    ref_txt = adjustl(ref_txt)
  end if

  mups = real(n, real64)**2 * real(n_iter, real64) / t_s / 1.0e6_real64

  write(*,'(A,",",I0,",",I0,",",ES10.3,",",ES11.4,",",ES11.4,",",A,",",F0.4,",",F0.1)') &
       "MIX", n, n_iter, last_update, l2, linf, trim(ref_txt), t_s, mups
end program jacobi_mixed
