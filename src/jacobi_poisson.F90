! Jacobi solver for the 2D Poisson equation  -Laplace(u) = f  on the unit square,
! u = 0 on the boundary, f = sin(2 pi x) sin(2 pi y)  (exact u = f / (8 pi^2)).
!
! The working precision `wp` is chosen at compile time:
!   default  -> FP64 (real64)
!   -DFP32   -> FP32 (real32)
! The error against the exact solution is always computed in FP64, so the
! two builds are measured with the same ruler.
!
! Both builds run the SAME fixed number of sweeps, so the timing compares
! the cost per sweep and the error compares what each precision can reach.
!
! Usage: ./jacobi_fpXX [N] [iterations] [out_file] [ref_file]
!   N           interior nodes per direction (default 100)
!   iterations  number of Jacobi sweeps, rounded up to an even number;
!               0 or "-" = default 8*(N+1)^2 (FP64 converges to ~1e-12)
!   out_file    write the solution (FP64, raw stream) to this file; "-" = skip
!   ref_file    solution file written by another run (typically the FP64
!               build); the program then also reports the distance to it
! Output: one CSV line
!   precision,N,iterations,last_update,l2_exact,max_exact,l2_ref,time_s,Mupdates_per_s
! l2_exact : error vs the exact continuous solution (discretisation + rounding)
! l2_ref   : distance to the reference run (isolates the rounding effect); NA if no ref_file
! last_update = max |u_k - u_(k-1)| at the end: how far the iteration is from
! a fixed point (it stalls at rounding level in FP32).

module precision_mod
  use, intrinsic :: iso_fortran_env, only: real32, real64
  implicit none
#ifdef FP32
  integer, parameter :: wp = real32
  character(len=*), parameter :: prec_name = "FP32"
#else
  integer, parameter :: wp = real64
  character(len=*), parameter :: prec_name = "FP64"
#endif
end module precision_mod

module jacobi_mod
  use precision_mod, only: wp
  implicit none
contains

  ! One Jacobi sweep: uout = 0.25 * (4 neighbours of uin + h^2 f)
  ! g already holds h^2 * f. First index is the inner (contiguous) loop.
  subroutine sweep(n, uin, uout, g)
    integer, intent(in) :: n
    real(wp), intent(in)  :: uin(0:,0:), g(0:,0:)
    real(wp), intent(inout) :: uout(0:,0:)
    integer :: i, j
    real(wp), parameter :: quarter = 0.25_wp
    do j = 1, n
      do i = 1, n
        uout(i,j) = quarter * (uin(i-1,j) + uin(i+1,j) + uin(i,j-1) + uin(i,j+1) + g(i,j))
      end do
    end do
  end subroutine sweep

end module jacobi_mod

program jacobi_poisson
  use, intrinsic :: iso_fortran_env, only: real64, int64
  use precision_mod
  use jacobi_mod
  implicit none

  integer :: n, n_iter, k
  real(real64) :: h, x, y, pi, uex, d, l2, linf, t_s, mups, last_update, l2ref
  real(real64), allocatable :: ref(:,:)
  character(len=256) :: out_file, ref_file
  character(len=12) :: ref_txt
  integer :: u_io
  real(wp), allocatable :: a(:,:), b(:,:), g(:,:)
  integer(int64) :: c0, c1, rate
  character(len=64) :: arg
  integer :: i, j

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
  n_iter = 2 * ((n_iter + 1) / 2)      ! even: sweeps are done in pairs
  out_file = "-";  ref_file = "-"
  if (command_argument_count() >= 3) call get_command_argument(3, out_file)
  if (command_argument_count() >= 4) call get_command_argument(4, ref_file)

  pi = 4.0_real64 * atan(1.0_real64)
  h  = 1.0_real64 / real(n + 1, real64)

  ! ---- setup (a, b zero everywhere: boundary stays 0) ----------------
  allocate(a(0:n+1,0:n+1), b(0:n+1,0:n+1), g(0:n+1,0:n+1))
  a = 0.0_wp;  b = 0.0_wp;  g = 0.0_wp
  do j = 1, n
    y = real(j, real64) * h
    do i = 1, n
      x = real(i, real64) * h
      g(i,j) = real(h * h * sin(2.0_real64*pi*x) * sin(2.0_real64*pi*y), wp)
    end do
  end do

  ! ---- iterate (two sweeps per loop pass: a->b, b->a, no array copy) --
  call system_clock(c0, rate)
  do k = 1, n_iter, 2
    call sweep(n, a, b, g)
    call sweep(n, b, a, g)
  end do
  call system_clock(c1)
  t_s = real(c1 - c0, real64) / real(rate, real64)

  ! a is iterate n_iter, b is iterate n_iter-1
  last_update = real(maxval(abs(a(1:n,1:n) - b(1:n,1:n))), real64)

  ! ---- error vs exact solution, always in FP64 -----------------------
  l2 = 0.0_real64;  linf = 0.0_real64
  do j = 1, n
    y = real(j, real64) * h
    do i = 1, n
      x = real(i, real64) * h
      uex = sin(2.0_real64*pi*x) * sin(2.0_real64*pi*y) / (8.0_real64*pi*pi)
      d = real(a(i,j), real64) - uex
      l2 = l2 + d*d
      linf = max(linf, abs(d))
    end do
  end do
  l2 = h * sqrt(l2)          ! same discrete L2 norm as the Python version

  ! ---- optional: save the solution / compare with a reference run -----
  if (trim(out_file) /= "-") then
    open(newunit=u_io, file=trim(out_file), access="stream", form="unformatted", &
         status="replace", action="write")
    write(u_io) real(a(1:n,1:n), real64)
    close(u_io)
  end if
  ref_txt = "NA"
  if (trim(ref_file) /= "-") then
    allocate(ref(n,n))
    open(newunit=u_io, file=trim(ref_file), access="stream", form="unformatted", &
         status="old", action="read")
    read(u_io) ref
    close(u_io)
    l2ref = h * sqrt(sum((real(a(1:n,1:n), real64) - ref)**2))
    write(ref_txt, '(ES11.4)') l2ref
    ref_txt = adjustl(ref_txt)
  end if

  mups = real(n, real64)**2 * real(n_iter, real64) / t_s / 1.0e6_real64

  write(*,'(A,",",I0,",",I0,",",ES10.3,",",ES11.4,",",ES11.4,",",A,",",F0.4,",",F0.1)') &
       prec_name, n, n_iter, last_update, l2, linf, trim(ref_txt), t_s, mups
end program jacobi_poisson
